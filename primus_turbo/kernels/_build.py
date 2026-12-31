###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Build a Kernel Cell's native code and load a Cell's entry.

A Cell's native code is compiled with the package: ``setup.py`` calls ``build(cell)`` for each Cell of the
architectures it builds for, and the install fails when one does not compile. In a source checkout,
``python -m primus_turbo.kernels build`` does the same after an edit. Nothing compiles a Cell when it is
loaded: a Cell without a build of its current source cannot be loaded, and ``available`` says so.

``build(cell)`` runs the commands of the manifest's ``build`` key in the Cell directory and publishes what
they wrote as ``<cell>/_built/<key>``, which the package ships. The key is a hash of what the build is made
from: the Cell's source hash (manifest, ``src/``, the components it uses), the toolchain and what it takes
from outside (``external``). A build is made in a temporary directory and renamed to ``<key>`` when it is
complete; then the builds of other keys are removed (a process keeps a library it has loaded).

``built(cell)`` looks for the build of the Cell's current source and third-party sources, without asking the
compiler: the machine that runs an installed package need not have the one that built it, or any.

``entry(cell, layout)`` returns a Cell's entry as a callable with the calling convention of its harness,
``fn(*operands, out, **form)``: a Python entry is imported, a native entry is loaded from its build with ctypes
and bound by the Cell's own ``src/bind.py`` (``bind(function, name)``), which knows the C signature of its code.
Tests, benchmark and dispatch all call a Cell through it.

``request(cell, shape, ...)`` words a call as a Cell's ``supports`` function receives it, and ``accepts(cell,
request)`` says whether the Cell takes it. They read the manifest, the words of the contract (the literals of its
module, never its code) and the Cell's ``supports`` function. Nothing here chooses a Cell. Importing this module
imports no framework.
"""

import ctypes
import ctypes.util
import fnmatch
import functools
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import _cell

PREBUILT = "_built"  # <cell>/_built/<key>/: the build of a Cell, shipped inside the package
TEMPORARY = ".tmp."  # <key>.tmp.<random>/: a build that is not complete, or was interrupted
INFO = "build.json"
LOG = "build.log"
BIND = "src/bind.py:bind"  # of a Cell with native entries: makes a C function the callable of its calling convention
_ROCM_FALLBACK = "/opt/rocm"
_TOOLCHAIN = {}
_LIBRARIES = {}
_THIRD_PARTY = re.compile(r"\$\{?THIRD_PARTY\}?/([\w.\-]+(?:/[\w.\-]+)*)")
_VERSION_DEFINE = re.compile(r"^#define\s+\w*VERSION\w*\s+(\S+)", re.MULTILINE)
_FLAGS = ("HIPCC_COMPILE_FLAGS_APPEND", "HIPCC_LINK_FLAGS_APPEND")


class BuildError(RuntimeError):
    """A Cell's build failed, or a Cell cannot be built or loaded here."""


def rocm_home():
    """The ROCm installation: ``ROCM_HOME`` / ``ROCM_PATH``, else the ROCm SDK Python packages,
    else the directory above ``hipcc``, else ``/opt/rocm``. None when there is none."""
    home = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")  # envs: allow (ROCm's variables)
    if home:
        return home
    for package in ("_rocm_sdk_devel", "_rocm_sdk_core"):
        spec = importlib.util.find_spec(package)
        if spec is not None and spec.origin is not None:
            return str(Path(spec.origin).parent.resolve())
    hipcc = shutil.which("hipcc")
    if hipcc:
        home = Path(os.path.realpath(hipcc)).parent.parent
        return str(home.parent if home.name == "hip" else home)
    return _ROCM_FALLBACK if os.path.isdir(_ROCM_FALLBACK) else None


def hipcc():
    """The path of ``hipcc`` (``HIPCC`` overrides), or None."""
    override = os.environ.get("HIPCC")  # envs: allow (the toolchain's variable)
    if override:
        return override
    home = rocm_home()
    path = os.path.join(home, "bin", "hipcc") if home else None
    return path if path and os.path.isfile(path) else shutil.which("hipcc")


def toolchain():
    """What identifies the compiler for the build key: the text of ``hipcc --version``."""
    compiler = hipcc()
    if compiler not in _TOOLCHAIN:
        text = "no hipcc"
        if compiler:
            try:
                run = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=120)
                text = f"{compiler}\n{run.stdout.strip()}"
            except (OSError, subprocess.SubprocessError) as e:
                text = f"{compiler}\n{e}"
        _TOOLCHAIN[compiler] = text
    return _TOOLCHAIN[compiler]


def _generated(path):
    """Whether hipify wrote ``path`` beside its source (``x_hip.h`` from ``x.h``, ``x.hip`` from ``x.cu``), as a build of
    a source tree does."""
    if path.suffix == ".hip":
        return path.with_suffix(".cu").is_file()
    return path.stem.endswith("_hip") and path.with_name(path.name.replace("_hip.", ".")).is_file()


def _files(directory):
    """The files under a directory, without those a build wrote."""
    files = (p for p in Path(directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    return sorted(p for p in files if not _generated(p))


def _components(cell_dir, root):
    """The components a Cell uses, directly or through another component, sorted."""
    try:
        todo = list(_cell._yaml(Path(cell_dir) / _cell.MANIFEST).get("common_deps") or [])
    except (_cell.CellError, AttributeError):
        return []
    seen = set()
    while todo:
        path = todo.pop()
        if isinstance(path, str) and path not in seen:
            seen.add(path)
            try:
                todo += _cell.load_component(path, root).get("common_deps") or []
            except _cell.CellError:
                pass  # `python -m primus_turbo.kernels check` reports it; the hash covers what exists
    return sorted(seen)


def _component_files(component, root):
    """``(headers and modules, compile units)`` of a component. The units (``sources`` in its manifest) are
    built into the package's own library; a Cell gets one only when it names it."""
    directory = _cell.component_dir(component, root)
    try:
        named = _cell.unit_files(directory, _cell.load_component(component, root).get("sources") or [])
    except _cell.CellError:
        named = []
    files = [p for p in _files(directory) if p != directory / _cell.COMPONENT]
    return [p for p in files if p not in named], [p for p in files if p in named]


def _names(text, unit):
    """Whether ``text`` (of a build command, a script, a source) names the compile unit ``unit``, or a
    pattern it may be one of."""
    if unit.name.encode() in text:
        return True
    globs = re.findall(rb"[^\s\"'/\0]*[*?\[][^\s\"'/\0]*", text)
    return any(fnmatch.fnmatchcase(unit.name, g.decode("utf-8", "replace")) for g in globs if b"." in g)


def source_hash(cell_dir, root=None):
    """sha256 over the bytes of the files a Cell is built and run from: its ``manifest.yaml``, every file under its
    ``src/``, and the files of the common components it uses, directly or through another component. A compile unit
    of a component counts only for a Cell that builds it. ``root`` is the package directory that holds ``kernels/``
    and ``common/``; by default the one this Cell is in."""
    cell_dir = Path(cell_dir)
    root = Path(root) if root is not None else cell_dir.resolve().parents[3]
    parts = {_cell.MANIFEST: (cell_dir / _cell.MANIFEST).read_bytes()}
    parts.update((p.relative_to(cell_dir).as_posix(), p.read_bytes()) for p in _files(cell_dir / "src"))
    units = {}

    def name(path):
        return path.relative_to(root).as_posix()

    for component in _components(cell_dir, root):
        files, compiled = _component_files(component, root)
        parts.update((name(p), p.read_bytes()) for p in files)
        units.update((p, p.read_bytes()) for p in compiled)
    # a unit may name another one
    new = list(parts.values())
    while new:
        text = b"\0".join(new)
        named = [p for p in units if _names(text, p)]
        new = [units[p] for p in named]
        parts.update((name(p), units.pop(p)) for p in named)
    digest = hashlib.sha256()
    for part in sorted(parts):
        digest.update(part.encode() + b"\0" + hashlib.sha256(parts[part]).digest())
    return digest.hexdigest()


def steps(cell):
    """The build commands of a Cell, as a list (empty for a Cell without native code)."""
    build_ = cell.manifest.get("build")
    return [] if build_ is None else [build_] if isinstance(build_, str) else list(build_)


def _third_party_paths(cell):
    """The paths under ``$THIRD_PARTY`` that a Cell's build commands and scripts name."""
    scripts = [p.read_text(encoding="utf-8", errors="replace") for p in cell.path.glob("src/**/*.sh")]
    return sorted({m for text in steps(cell) + scripts for m in _THIRD_PARTY.findall(text)})


def _tree_hash(directory):
    """sha256 of the names and contents of the files under a directory, or of the one file it names."""
    if Path(directory).is_file():
        return hashlib.sha256(Path(directory).read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def third_party(cell):
    """``{path: sha256}`` of the third-party directories and files a Cell is built from, by content, so that an
    edited or updated submodule counts; None for one that is not here (an installed package, a
    submodule that is not checked out). Every call reads the files: a process that lives long (a coding
    agent) edits them between two builds."""
    root = cell.root.parent / "3rdparty"
    paths = {p: root / p for p in _third_party_paths(cell)}
    present = {p: d.is_file() or (d.is_dir() and any(d.iterdir())) for p, d in paths.items()}
    return {p: _tree_hash(d) if present[p] else None for p, d in paths.items()}


def external(cell):
    """What a build depends on besides the Cell's source and the compiler: the ROCm and hipBLASLt
    versions it links to, third-party sources, and the flags hipcc takes from the environment."""
    home, found = rocm_home(), {}
    for name, file in (("rocm", ".info/version"), ("hipblaslt", "include/hipblaslt/hipblaslt-version.h")):
        path = Path(home or "") / file
        text = path.read_text(encoding="utf-8", errors="replace") if home and path.is_file() else None
        if text and name == "hipblaslt":
            text = " ".join(_VERSION_DEFINE.findall(text))
        found[name] = text and text.strip()
    return {
        **found,
        "third_party": third_party(cell),
        "flags": {name: os.environ.get(name) for name in _FLAGS},  # envs: allow (the toolchain's variables)
    }


class _Inputs:
    """What one build or one look for a build of a Cell starts from, each part read once, when it is
    first asked for. The key, the search for a build and the metadata of a build are of the same
    reading. Make a new one for every build and every query, never keep one."""

    def __init__(self, cell):
        self.cell = cell

    @functools.cached_property
    def source(self):
        return source_hash(self.cell.path, self.cell.root)

    @functools.cached_property
    def external(self):
        return external(self.cell)

    @property
    def third_party(self):
        return self.external["third_party"]

    @functools.cached_property
    def key(self):
        text = "\0".join((self.source, toolchain(), json.dumps(self.external, sort_keys=True)))
        return hashlib.sha256(text.encode()).hexdigest()[:16]


def build_key(cell):
    """The name of a Cell's build: a hash of its source, the toolchain and ``external``."""
    return _Inputs(cell).key


def _complete(directory):
    return (Path(directory) / INFO).is_file()


def _built(inputs):
    """The build in ``<cell>/_built`` of the Cell's current source, or None. Third-party sources count where
    they are (a checkout), not where they are not (an installed package)."""
    parent = inputs.cell.path / PREBUILT
    builds = sorted(info.parent for info in parent.glob(f"*/{INFO}") if TEMPORARY not in info.parent.name)
    if not builds:
        return None
    source, sources = inputs.source, {p: h for p, h in inputs.third_party.items() if h is not None}
    for directory in builds:
        try:
            found = json.loads((directory / INFO).read_text(encoding="utf-8"))
            used = found.get("external", {}).get("third_party", {})
            if found.get("source") == source and all(used.get(p) == h for p, h in sources.items()):
                return directory
        except (OSError, ValueError):
            continue
    return None


def built(cell):
    """The directory holding the build of a Cell's current source, or None."""
    return _built(_Inputs(cell))


def _installed(library):
    """Whether this installation has a library a Cell calls: hipBLASLt in the ROCm it runs on, CK built into the
    package (``PRIMUS_TURBO_BUILD_CK``, recorded in ``primus_turbo/_build_info.py``)."""
    if library == "ck":
        try:
            from primus_turbo._build_info import BUILD_CK_BACKEND
        except ImportError:
            return False
        return bool(BUILD_CK_BACKEND)
    home = rocm_home()
    found = home is not None and any(Path(home, "lib").glob("libhipblaslt.so*"))
    return found or ctypes.util.find_library("hipblaslt") is not None


def missing(cell):
    """The libraries a Cell calls (its manifest's ``requires``) that this installation does not have."""
    return [library for library in getattr(cell, "requires", []) if not _installed(library)]


def available(cell):
    """Whether a Cell can be loaded here: it has no native code, or a build of its current source; and the libraries
    it calls are installed."""
    return (not steps(cell) or built(cell) is not None) and not missing(cell)


def environment(cell, out):
    """The variables a build command sees besides the caller's: ``OUT`` (where to write),
    ``COMMON`` (the components), ``OPERATOR_COMMON`` (those of the Cell's operator, ``kernels/<operator>/_common``),
    ``CELL``, ``HIPCC``, ``ROCM_HOME``, ``ARCH_FLAGS``
    (``--offload-arch=...`` for each architecture of the Cell) and ``THIRD_PARTY`` (the
    ``3rdparty`` directory of the source checkout)."""
    env = dict(os.environ)  # envs: allow (a build command sees the caller's environment)
    env.update(
        OUT=str(out),
        CELL=str(cell.path),
        COMMON=str(cell.root / _cell.COMMON),
        OPERATOR_COMMON=str(cell.root / _cell.KERNELS / cell.operator / _cell.OPERATOR_COMMON),
        THIRD_PARTY=str(cell.root.parent / "3rdparty"),
        ARCH_FLAGS=" ".join(f"--offload-arch={arch}" for arch in cell.archs),
    )
    if hipcc():
        env["HIPCC"] = hipcc()
    if rocm_home():
        env["ROCM_HOME"] = rocm_home()
    return env


def build(cell):
    """``<cell>/_built/<key>``, the build of a Cell, made if there is none of this key; the builds of other keys
    are removed then. The commands run with ``bash -euo pipefail`` in the Cell directory and write to ``$OUT``, a
    new directory that is published only when every command succeeded. Raises ``BuildError`` with the end of the
    log when a command fails."""
    if not steps(cell):
        raise BuildError(f"{cell.kernel_id}: no build step in its manifest")
    inputs = _Inputs(cell)
    parent = cell.path / PREBUILT
    out = parent / inputs.key
    if not _complete(out):
        parent.mkdir(parents=True, exist_ok=True)
        out = _make(inputs, parent)
    for other in parent.iterdir():
        if other.name == out.name or TEMPORARY in other.name:
            continue
        if other.is_dir():
            shutil.rmtree(other, ignore_errors=True)
        else:
            other.unlink(missing_ok=True)
    return out


def _make(inputs, parent):
    """Run the build commands of a Cell and publish the result under ``parent``."""
    cell, key, commands = inputs.cell, inputs.key, steps(inputs.cell)
    out = Path(tempfile.mkdtemp(prefix=f"{key}{TEMPORARY}", dir=parent))
    try:
        env = environment(cell, out)
        with open(out / LOG, "w", encoding="utf-8") as log:
            for command in commands:
                log.write(f"$ {command}\n")
                log.flush()
                run = subprocess.run(
                    ["bash", "-euo", "pipefail", "-c", command],
                    cwd=cell.path,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                if run.returncode:
                    log.flush()
                    tail = (out / LOG).read_text(encoding="utf-8", errors="replace")[-4000:]
                    raise BuildError(f"{cell.kernel_id}: build failed (exit {run.returncode}):\n{tail}")
        info = {
            "kernel": cell.kernel_id,
            "key": key,
            "source": inputs.source,
            "toolchain": toolchain(),
            "external": inputs.external,
            "commands": commands,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (out / INFO).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        final = parent / key
        try:
            os.rename(out, final)
        except OSError:  # published meanwhile by another build of the same key
            if not _complete(final):
                raise
            shutil.rmtree(out, ignore_errors=True)
        return final
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise


def library(cell, file):
    """The library ``file`` of the build of a Cell's current source. Each build is loaded once per process: after a
    rebuild the new one is loaded, and functions taken from the one before stay valid."""
    out = built(cell)
    if out is None:
        raise BuildError(
            f"{cell.kernel_id}: its native code is not built for its current source. It is built with the package;"
            f" in a source checkout, after an edit: python -m primus_turbo.kernels build {cell.kernel_id}"
        )
    path = (out / file).resolve()
    if not path.is_relative_to(out.resolve()) or not path.is_file():
        raise BuildError(f"{cell.kernel_id}: {file} is not a file of its build output {out}")
    if path not in _LIBRARIES:
        _LIBRARIES[path] = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL)
    return _LIBRARIES[path]


def entry(cell, layout=None):
    """The entry of a Cell for the calls of ``layout`` as a callable ``fn(*operands, out, **form)``, which every user of a
    Cell calls: its tests, its benchmark and the operators.

    ``cell`` is a ``Cell`` or a kernel ID of this package. A Python Cell has one entry, ``run``; the layout is bound
    to it where the Cell has several. A native one (``abi: c``) has a symbol per layout, which ``bind(function, name)``
    of the Cell's ``src/bind.py`` makes that callable, ``name`` being the entry's name in the manifest; the framework
    that owns the GPU runtime must already be imported. ``layout`` may be left out for a Cell of one; for an operator
    without layouts it names one of several entries. Under a contract of several ``ENTRIES`` (fwd and bwd) the result
    is ``{entry: callable}``, which the contract's harness calls, and an entry's name returns that one alone."""
    if isinstance(cell, str):
        cell = _cell.by_id(cell)
    absent = missing(cell)
    if absent:
        raise BuildError(
            f"{cell.kernel_id}: it calls {', '.join(absent)}, which this installation does not have"
        )
    entries, layouts = cell.entries, {name.lower(): name for name in cell.layouts}
    named = _words(cell.root, cell.operator, cell.harness).get("ENTRIES")
    if named:  # a contract of several entries: the layout is how the operands are stored, not an argument
        if layout is not None and layout in entries:
            return _load(cell, layout)
        if layout is not None and layouts and layout.lower() not in layouts:
            raise BuildError(f"{cell.kernel_id}: no layout {layout!r} (it has {cell.layouts})")
        return {name: _load(cell, name) for name in named}
    asked = layout.lower() if layout is not None else next(iter(layouts)) if len(layouts) == 1 else None
    if asked is not None and layouts and asked not in layouts:
        raise BuildError(f"{cell.kernel_id}: no layout {layout!r} (it has {cell.layouts})")
    if asked is None and max(len(entries), len(layouts)) > 1:
        raise BuildError(f"{cell.kernel_id}: name one of its layouts {cell.layouts or sorted(entries)}")
    name = asked if len(entries) > 1 else next(iter(entries))
    if name not in entries:
        raise BuildError(f"{cell.kernel_id}: no entry {name!r} (it has {sorted(entries)})")
    function = _load(cell, name)
    if entries[name].rsplit(":", 1)[0].endswith(".py") and len(layouts) > 1:
        return functools.partial(function, layout=layouts[asked])
    return function


def _load(cell, name):
    """The entry ``name`` of a Cell as a callable: a Python one imported, a native one bound by its ``src/bind.py``."""
    file, symbol = cell.entries[name].rsplit(":", 1)
    if file.endswith(".py"):
        if cell.root.resolve() != _cell.PACKAGE_ROOT.resolve():
            raise BuildError(f"{cell.kernel_id}: a Python entry is imported from this package only")
        module = ".".join((cell.module, *Path(file).with_suffix("").parts))
        return getattr(importlib.import_module(module), symbol)
    abi = cell.abis[name]
    if abi != "c":
        raise BuildError(
            f"{cell.kernel_id}: entry {name} has abi {abi}, which its framework loads, not this tool"
        )
    file_of_bind, bind_symbol = BIND.split(":")
    if not (cell.path / file_of_bind).is_file():
        raise BuildError(f"{cell.kernel_id}: a native entry is bound by {BIND} of its Cell, which has none")
    if cell.root.resolve() != _cell.PACKAGE_ROOT.resolve():
        raise BuildError(f"{cell.kernel_id}: {BIND} is imported from this package only")
    module = ".".join((cell.module, *Path(file_of_bind).with_suffix("").parts))
    bind = getattr(importlib.import_module(module), bind_symbol)
    function = getattr(library(cell, file), symbol, None)
    if function is None:
        raise BuildError(f"{cell.kernel_id}: {file} exports no symbol {symbol}")
    return bind(function, name)


def supports(cell):
    """The Cell's ``supports`` function (see the contract), or None when it declares none: then
    every request its ``shapes`` cover is one to try."""
    return _declared(cell, "supports")


@functools.lru_cache(maxsize=None)
def _words(root, operator, harness):
    """The words of a Cell's contract (``_cell.contract_constants``; the field ``harness`` of its manifest names it),
    read once per process: ``{}`` without them."""
    constants, error = _cell.contract_constants(root, operator, harness)
    if error:
        raise _cell.CellError(error)
    return constants or {}


def request(cell, shape, layout=None, precision=None, contiguous=True, form=None, arch=None):
    """One call without its data, as a Cell's ``supports`` function receives it: the layout, the precision, the shape
    fields, whether the operands are contiguous, and every field of the harness's ``TAKES``, the default for those
    ``form`` leaves out; ``arch``, the architecture of the GPU it runs on, where it is known, for a generic Cell whose
    limits differ from one architecture to another (a ``supports`` function holds a call without it to all of them).
    ``layout`` and ``precision`` default to the Cell's first. ``ValueError`` for a call that the words of the contract
    do not describe; what else a harness requires of its inputs, its ``check`` says."""
    if isinstance(cell, str):
        cell = _cell.by_id(cell)
    words = _words(cell.root, cell.operator, cell.harness)
    layout = (cell.layouts or [None])[0] if layout is None else layout
    precision = cell.precisions[0] if precision is None else precision
    fields = words.get("FIELDS") or list(cell.manifest["shapes"][0])
    if sorted(shape) != sorted(fields) or not all(isinstance(shape[f], int) and shape[f] > 0 for f in fields):
        raise ValueError(f"a shape gives a positive integer for each of {list(fields)}, not {shape!r}")
    if layout not in words.get("LAYOUTS", [layout]):
        raise ValueError(f"layout must be one of {words['LAYOUTS']}, not {layout!r}")
    if precision not in words.get("PRECISIONS", [precision]):
        raise ValueError(f"precision must be one of {words['PRECISIONS']}, not {precision!r}")
    takes, form = words.get("TAKES") or {}, dict(form or {})
    for field, value in form.items():
        if field not in takes or value not in takes[field]:
            raise ValueError(f"no form {field}={value!r}; the forms are {takes}")
    defaults = {field: values[0] for field, values in takes.items()}
    call = {"layout": layout, "precision": precision, **shape, "contiguous": bool(contiguous)}
    return {**call, **defaults, **form, **({"arch": arch} if arch is not None else {})}


def accepts(cell, request):
    """Whether a Cell takes a call (``request``): its manifest declares the layout, the precision and the form, its
    ``shapes`` cover the shape, and its ``supports`` function, if it has one, agrees. Imports that function only: no
    framework and no GPU."""
    if isinstance(cell, str):
        cell = _cell.by_id(cell)
    words = _words(cell.root, cell.operator, cell.harness)
    layout_ok = request["layout"] in cell.layouts if cell.layouts else request["layout"] is None
    if not layout_ok or request["precision"] not in cell.precisions:
        return False
    takes = words.get("TAKES") or {}
    if not all(request[f] in cell.takes.get(f, values[:1]) for f, values in takes.items()):
        return False
    fields = words.get("FIELDS") or list(cell.manifest["shapes"][0])
    if not cell.covers({field: request[field] for field in fields}):
        return False
    fn = supports(cell)
    return fn is None or bool(fn(request))


def explain(cell):
    """The Cell's ``explain`` function, ``fn(shape, precision[, accumulate=]) -> {"source", "config", ...}``: the
    configuration it runs for a shape and the row or rule that is from. None when it declares none."""
    return _declared(cell, "explain")


def _declared(cell, key):
    if isinstance(cell, str):
        cell = _cell.by_id(cell)
    ref = cell.manifest.get(key)
    if ref is None:
        return None
    if cell.root.resolve() != _cell.PACKAGE_ROOT.resolve():
        raise BuildError(f"{cell.kernel_id}: {key} is imported from this package only")
    file, symbol = ref.rsplit(":", 1)
    module = ".".join((cell.module, *Path(file).with_suffix("").parts))
    return getattr(importlib.import_module(module), symbol)
