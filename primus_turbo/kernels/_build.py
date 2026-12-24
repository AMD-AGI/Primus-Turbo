###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Build a Kernel Cell's native code and load a Cell's entry.

``build(cell)`` runs the commands of the manifest's ``build`` key in the Cell directory and
returns the directory they wrote to. The output is cached: a Cell is rebuilt only when something it
is built from changes: its source hash (manifest, ``src/``, the components it uses), the toolchain,
or what it takes from outside (``external``). One Cell builds into one directory of its own; a Cell
that does not compile fails alone.

``entry(cell)`` returns a Cell's entry as a callable with its operator's calling convention: a
Python entry is imported, a native entry is built if needed, loaded with ctypes and bound by the
operator's harness (``kernels/<operator>/_harness/<harness>.py: bind_native``).

Nothing here chooses a Cell, checks a request against it, or is called by a public operator unless
that operator was asked to use a Cell. Importing this module imports no framework.
"""

import ctypes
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

import primus_turbo.common.envs as envs

from . import _cell

CACHE_ENV = "PRIMUS_TURBO_KERNEL_CACHE"
PREBUILT = "_built"  # <cell>/_built/<key>/: a build shipped inside an installed package
INFO = "build.json"
LOG = "build.log"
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
    """What identifies the compiler for the build cache: the text of ``hipcc --version``."""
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


def source_hash(cell):
    from primus_turbo.kernels import _records as records  # no framework is imported by this

    return records.source_hash(cell.path, cell.root)


def steps(cell):
    """The build commands of a Cell, as a list (empty for a Cell without native code)."""
    build_ = cell.manifest.get("build")
    return [] if build_ is None else [build_] if isinstance(build_, str) else list(build_)


def _third_party_paths(cell):
    """The paths under ``$THIRD_PARTY`` that a Cell's build commands and scripts name."""
    scripts = [p.read_text(encoding="utf-8", errors="replace") for p in cell.path.glob("src/**/*.sh")]
    return sorted({m for text in steps(cell) + scripts for m in _THIRD_PARTY.findall(text)})


@functools.lru_cache(maxsize=None)
def _tree_hash(directory):
    digest = hashlib.sha256()
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def third_party(cell):
    """``{path: sha256}`` of the third-party sources a Cell is built from, by content, so that an
    edited or updated submodule counts; None for one that is not here (an installed package, a
    submodule that is not checked out)."""
    root = cell.root.parent / "3rdparty"
    present = {p: (root / p).is_dir() and any((root / p).iterdir()) for p in _third_party_paths(cell)}
    return {p: _tree_hash(root / p) if here else None for p, here in present.items()}


def _harness(cell):
    """The module of the harness a Cell implements, from this package, or None when there is none."""
    if not _cell.harness_path(_cell.PACKAGE_ROOT, cell.operator, cell.harness).is_file():
        return None
    return importlib.import_module(_cell.harness_module(cell.operator, cell.harness))


def external(cell):
    """What a build depends on besides the Cell's source and the compiler: the ROCm and hipBLASLt
    versions it links to, third-party sources, the C signature its harness calls it with, and the
    flags hipcc takes from the environment."""
    home, found = rocm_home(), {}
    for name, file in (("rocm", ".info/version"), ("hipblaslt", "include/hipblaslt/hipblaslt-version.h")):
        path = Path(home or "") / file
        text = path.read_text(encoding="utf-8", errors="replace") if home and path.is_file() else None
        if text and name == "hipblaslt":
            text = " ".join(_VERSION_DEFINE.findall(text))
        found[name] = text and text.strip()
    harness = _harness(cell)
    return {
        **found,
        "third_party": third_party(cell),
        "signature": getattr(harness, "NATIVE_SIGNATURE", None),
        "flags": {name: os.environ.get(name) for name in _FLAGS},  # envs: allow (the toolchain's variables)
    }


def build_key(cell):
    """The name of a Cell's build: a hash of its source, the toolchain and ``external``."""
    text = "\0".join((source_hash(cell), toolchain(), json.dumps(external(cell), sort_keys=True)))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def cache_dir():
    return Path(envs.PRIMUS_TURBO_KERNEL_CACHE or Path.home() / ".cache" / "primus_turbo" / "kernels")


def _complete(directory):
    return (Path(directory) / INFO).is_file()


def _shipped(cell):
    """A build shipped inside the package (``<cell>/_built/*``) of the Cell's current source. The
    compiler is not asked: the machine that runs an installed package need not have the one that
    built it, or any. Third-party sources count where they are (a checkout), not where they are not."""
    source, sources = source_hash(cell), {p: h for p, h in third_party(cell).items() if h is not None}
    for info in sorted((cell.path / PREBUILT).glob(f"*/{INFO}")):
        try:
            found = json.loads(info.read_text(encoding="utf-8"))
            used = found.get("external", {}).get("third_party", {})
            if found.get("source") == source and all(used.get(p) == h for p, h in sources.items()):
                return info.parent
        except (OSError, ValueError):
            continue
    return None


def built(cell):
    """The directory holding the current build of a Cell, or None: one shipped with the package
    first, then the cache (keyed by source and compiler)."""
    shipped = _shipped(cell)
    if shipped is not None:
        return shipped
    directory = cache_dir().joinpath(*cell.kernel_id.split("/")) / build_key(cell)
    return directory if _complete(directory) else None


def available(cell):
    """Whether a Cell can be loaded here without being told more: it has no native code, or a
    current build of it, or a compiler and its third-party sources to build it with."""
    if not steps(cell) or built(cell) is not None:
        return True
    compiler = hipcc()
    return bool(compiler) and os.path.isfile(compiler) and None not in third_party(cell).values()


def environment(cell, out):
    """The variables a build command sees besides the caller's: ``OUT`` (where to write),
    ``COMMON`` (the components), ``CELL``, ``HIPCC``, ``ROCM_HOME``, ``ARCH_FLAGS``
    (``--offload-arch=...`` for each architecture of the Cell) and ``THIRD_PARTY`` (the
    ``3rdparty`` directory of a source checkout, which an installed package does not have)."""
    env = dict(os.environ)  # envs: allow (a build command sees the caller's environment)
    env.update(
        OUT=str(out),
        CELL=str(cell.path),
        COMMON=str(cell.root / _cell.COMMON),
        THIRD_PARTY=str(cell.root.parent / "3rdparty"),
        ARCH_FLAGS=" ".join(f"--offload-arch={arch}" for arch in cell.archs),
    )
    if hipcc():
        env["HIPCC"] = hipcc()
    if rocm_home():
        env["ROCM_HOME"] = rocm_home()
    return env


def build(cell, force=False, into=None):
    """Build a Cell and return the directory of the result.

    The commands run with ``bash -euo pipefail`` in the Cell directory and write to ``$OUT``, a new
    directory that becomes the cached build only when every command succeeded. ``into`` names the
    parent directory to publish under instead of the cache (``<cell>/_built`` when packaging).
    Raises ``BuildError`` with the end of the log when a command fails."""
    commands = steps(cell)
    if not commands:
        raise BuildError(f"{cell.kernel_id}: no build step in its manifest")
    if not force and into is None and built(cell) is not None:
        return built(cell)
    key = build_key(cell)
    parent = Path(into) if into is not None else cache_dir().joinpath(*cell.kernel_id.split("/"))
    final = parent / key
    if not force and _complete(final):
        return final
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{key}.tmp.", dir=parent))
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
            "source": source_hash(cell),
            "toolchain": toolchain(),
            "external": external(cell),
            "commands": commands,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (out / INFO).write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if force and final.exists():
            shutil.rmtree(final)
        try:
            os.rename(out, final)
        except OSError:  # another process published the same build first
            if not _complete(final):
                raise
            shutil.rmtree(out, ignore_errors=True)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return final


def library(cell, file):
    """The built library ``file`` of a Cell, loaded once per process (building it if needed)."""
    out = built(cell) or build(cell)
    path = (out / file).resolve()
    if not path.is_relative_to(out.resolve()) or not path.is_file():
        raise BuildError(f"{cell.kernel_id}: {file} is not a file of its build output {out}")
    if path not in _LIBRARIES:
        _LIBRARIES[path] = ctypes.CDLL(str(path), mode=os.RTLD_LOCAL)
    return _LIBRARIES[path]


def entry(cell, name=None):
    """The entry ``name`` of a Cell (its only entry by default) as a callable.

    ``cell`` is a ``Cell`` or a kernel ID of this package. A Python entry is the function itself.
    A native entry with ``abi: c`` is bound by the operator's harness, which defines the C
    signature; the framework that owns the GPU runtime must already be imported."""
    if isinstance(cell, str):
        cell = _cell.by_id(cell)
    entries = cell.entries
    if name is None:
        if len(entries) != 1:
            raise BuildError(f"{cell.kernel_id}: name one of its entries {sorted(entries)}")
        name = next(iter(entries))
    if name not in entries:
        raise BuildError(f"{cell.kernel_id}: no entry {name!r} (it has {sorted(entries)})")
    file, symbol = entries[name].rsplit(":", 1)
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
    harness = _harness(cell)
    if not hasattr(harness, "bind_native"):
        raise BuildError(f"{cell.kernel_id}: the harness {cell.harness} defines no C signature (bind_native)")
    function = getattr(library(cell, file), symbol, None)
    if function is None:
        raise BuildError(f"{cell.kernel_id}: {file} exports no symbol {symbol}")
    return harness.bind_native(function, cell, name)


def supports(cell):
    """The Cell's ``supports`` function (see the contract), or None when it declares none: then
    every request its ``shapes`` cover is one to try."""
    return _declared(cell, "supports")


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
