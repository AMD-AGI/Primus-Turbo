#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Check the architecture manifests (``primus_turbo/arch/<arch>.py``) against the tree.

Usage: ``python tools/check_arch_layout.py [--list]`` from anywhere in the repository.

For every architecture that has a manifest:

  * everything the manifest lists exists: the modules of ``KERNELS`` and ``IMPLS``, the paths of
    ``SOURCES`` (a file, or a directory with what is under it; build products under
    ``primus_turbo/lib`` excepted), and every name and symbol ``FEATURES`` refers to;
  * every tracked path under ``primus_turbo/`` and ``csrc/`` whose name carries the architecture's
    tag is listed: the tag is a whole segment of a file or directory name, segments being
    separated by ``_`` or ``.`` (``gemm/gfx1250/``, ``attention_flydsl_gfx1250_mha_impl.py``).
    The ``__init__.py`` of a directory named after the architecture goes with what the manifest
    lists under that directory, and the ``.hip`` that hipify writes next to a listed ``.cu`` with it;
  * the architecture is a directory of its own: no directory name carries the tag next to other
    text (``hipkittens/gfx1250/mla/``, not ``hipkittens/gfx1250_mla/``), and under
    ``primus_turbo/flydsl/`` no file name carries it either (``<op>/<arch>/...``). The names that
    still do are the manifest's ``LEGACY_TAGGED``, one entry per name, a list that only gets
    shorter: an entry that is not such a name (its code moved, or it names a directory above
    one) is reported as well;
  * the tag is spelled one way: no name under those two trees has the gfx ID glued to other text
    or uses the product name (``mi455x``, ``mi455``) as a name segment instead.

So a new architecture-specific file is registered in the pull request that adds it, and the
manifest stays the complete answer to "where is this architecture's code". Tests and benchmarks
are not listed: a test opts in by its name or by a marker (``tests/conftest.py``). Kernel Cells
(``primus_turbo/kernels/<operator>/<arch>/<cell>/``) are not listed either: a Cell names its
architecture in its own ``manifest.yaml``, which ``python -m primus_turbo.kernels check`` holds
to its directory, so adding one edits no shared file.

``--list`` prints what each manifest claims. Exits 1 if anything is reported, 2 when it is not run
in a source tree (next to an installed package there is no ``csrc/`` to check). Imports nothing of
Primus-Turbo: the manifests are data-only modules, loaded by path.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG = "primus_turbo"
CHECKED_TREES = ("primus_turbo/", "csrc/")
FLYDSL_TREE = "primus_turbo/flydsl/"  # here no file name carries the tag either: <op>/<arch>/...
BUILD_PRODUCTS = ("primus_turbo/lib/",)
CELL_TREE = "primus_turbo/kernels/"  # Kernel Cells: checked by primus_turbo.kernels, not listed here
# Not source when the tree is walked instead of read from git: caches at any depth, build output
# and vendored code at the top only (primus_turbo/pytorch/dist/ is a source directory).
SKIP_PARTS = {"__pycache__", ".git"}
SKIP_TOP = {"build", "dist", "3rdparty"}


MANIFEST_FIELDS = ("ARCH", "PRODUCTS", "KERNELS", "IMPLS", "SOURCES", "FEATURES")


def known_archs() -> tuple:
    """``KNOWN_ARCHS`` of primus_turbo/arch/__init__.py, read without importing the package."""
    for node in ast.parse((REPO_ROOT / PKG / "arch" / "__init__.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "KNOWN_ARCHS" for t in node.targets
        ):
            return tuple(ast.literal_eval(node.value))
    return ()


def load_manifests() -> tuple[dict, list[str]]:
    """Every primus_turbo/arch/<name>.py other than __init__.py is a manifest. (manifests, errors)."""
    out, errors = {}, []
    for path in sorted((REPO_ROOT / PKG / "arch").glob("*.py")):
        if path.name == "__init__.py":
            continue
        spec = importlib.util.spec_from_file_location(f"_arch_manifest_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        missing = [f for f in MANIFEST_FIELDS if not hasattr(module, f)]
        if missing:
            errors.append(f"primus_turbo/arch/{path.name}: not a manifest, it lacks {', '.join(missing)}")
            continue
        out[path.stem] = module
    return out, errors


def tracked_paths() -> list[str]:
    """Tracked files when REPO_ROOT is the top of a git checkout, otherwise (an unpacked sdist, also
    one that sits inside some other repository) every file of the two trees."""
    try:
        # Its own .git: under a GIT_DIR that git exports (a hook, rebase --exec in a linked worktree)
        # git takes any directory for the top of that repository and lists that repository's files.
        if (REPO_ROOT / ".git").exists():
            run = {"cwd": REPO_ROOT, "capture_output": True, "check": True, "text": True}
            top = subprocess.run(["git", "rev-parse", "--show-toplevel"], **run).stdout.strip()
            if Path(top).resolve() == REPO_ROOT:
                # -z: the names as they are (git quotes a non-ASCII one otherwise), whatever their bytes
                out = subprocess.run(["git", "ls-files", "-z"], errors="surrogateescape", **run).stdout
                paths = [p for p in out.split("\0") if p]
                if paths:
                    return paths
    except (OSError, subprocess.CalledProcessError):
        pass
    return [
        p.relative_to(REPO_ROOT).as_posix()
        for tree in CHECKED_TREES
        for p in (REPO_ROOT / tree).rglob("*")
        if p.is_file()
        and not SKIP_PARTS & set(p.relative_to(REPO_ROOT).parts)
        and p.relative_to(REPO_ROOT).parts[0] not in SKIP_TOP
    ]


def module_path(module: str) -> tuple[str, bool] | None:
    """(repo-relative path, is a package) of a dotted module, None when the tree does not have it."""
    base = Path(*module.split("."))
    if (REPO_ROOT / base.with_suffix(".py")).is_file():
        return base.with_suffix(".py").as_posix(), False
    if (REPO_ROOT / base / "__init__.py").is_file():
        return base.as_posix(), True
    return None


def defines(path: Path, name: str) -> bool:
    """Whether the module binds ``name`` at module level: def / class / assignment / import, also
    inside a module-level ``if`` or ``try``."""

    def scan(body) -> bool:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                return True
            if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
                return True
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name:
                return True
            if isinstance(node, (ast.Import, ast.ImportFrom)) and any(
                (a.asname or a.name) == name for a in node.names
            ):
                return True
            if isinstance(node, ast.If) and (scan(node.body) or scan(node.orelse)):
                return True
            if isinstance(node, ast.Try) and (
                scan(node.body)
                or scan(node.orelse)
                or scan(node.finalbody)
                or any(scan(h.body) for h in node.handlers)
            ):
                return True
        return False

    return scan(ast.parse(path.read_text(encoding="utf-8")).body)


def claims(manifest) -> tuple[list[str], list[str]]:
    """(claimed path prefixes, errors) of one manifest."""
    prefixes, errors = [], []
    for table in ("KERNELS", "IMPLS"):
        for name, module in getattr(manifest, table).items():
            found = module_path(module)
            if found is None:
                errors.append(f"{table}[{name!r}]: no module {module}")
            else:
                prefixes.append(found[0] + ("/" if found[1] else ""))
    for source in manifest.SOURCES:
        if not (REPO_ROOT / source).exists() and not source.startswith(BUILD_PRODUCTS):
            errors.append(f"SOURCES: no path {source}")
        # a file is claimed by its path, a directory (or a build product that is not there) with what is under it
        prefixes.append(source if (REPO_ROOT / source).is_file() else source.rstrip("/") + "/")
    for feature, needs in manifest.FEATURES.items():
        for need in needs:
            if need.startswith("files:"):  # build products: not in the source tree
                continue
            name, _, symbol = need.partition(":")
            module = manifest.KERNELS.get(name) or manifest.IMPLS.get(name)
            if module is None:
                errors.append(f"FEATURES[{feature!r}]: {name!r} is neither in KERNELS nor in IMPLS")
                continue
            found = module_path(module)
            if symbol and found is not None:
                source = REPO_ROOT / found[0] / "__init__.py" if found[1] else REPO_ROOT / found[0]
                if not defines(source, symbol):
                    errors.append(f"FEATURES[{feature!r}]: {module} does not define {symbol}")
    return prefixes, errors


def arch_dir_init(path: str, arch: str, prefixes: list[str]) -> bool:
    """``<...>/<arch>/__init__.py`` when the manifest claims something else under that directory: the
    package file of an architecture directory, which only holds the kernel families below it."""
    head, _, name = path.rpartition("/")
    return (
        name == "__init__.py"
        and head.rpartition("/")[2] == arch
        and any(c.startswith(head + "/") for c in prefixes)
    )


def hipified_twin(path: str, prefixes: list[str]) -> bool:
    """``x.hip``, which hipify writes next to a listed ``x.cu`` in a build tree (walked, not read from git)."""
    return path.endswith(".hip") and path[: -len(".hip")] + ".cu" in prefixes


def tagged_names(path: str, arch: str) -> list[str]:
    """The names of a path that carry the tag without being exactly ``<arch>`` where they must not,
    each as its own path: a directory name (``.../gfx1250_mla/``, with the slash), and under
    FLYDSL_TREE the file name as well (``.../x_kernel_gfx1250.py``). Elsewhere a file name is where
    the tag goes (``x_flydsl_gfx1250_impl.py``, ``x_gfx1250.cu``)."""
    names = path.split("/")
    last = len(names) - 1
    return [
        "/".join(names[: i + 1]) + ("/" if i < last else "")
        for i, name in enumerate(names)
        if name != arch and arch in re.split(r"[_.]", name) and (i < last or path.startswith(FLYDSL_TREE))
    ]


def glued_tag(path: str, arch: str) -> bool:
    """Whether a name of the path has the gfx ID in a segment that is not exactly ``<arch>``
    (``x_kernelgfx1250.py``, ``GFX1250/``, ``gfx1250-mla/``)."""
    return any(
        arch in segment.lower() and segment != arch
        for name in path.split("/")
        for segment in re.split(r"[_.]", name)
    )


def check() -> tuple[list[str], dict]:
    listing = {}
    paths = [p for p in tracked_paths() if p.startswith(CHECKED_TREES) and not p.startswith(CELL_TREE)]
    manifests, errors = load_manifests()
    known = known_archs()
    for arch, manifest in manifests.items():
        if manifest.ARCH != arch:
            errors.append(f"primus_turbo/arch/{arch}.py: ARCH is {manifest.ARCH!r}")
        if arch not in known:
            errors.append(
                f"primus_turbo/arch/{arch}.py: {arch} is not in KNOWN_ARCHS of primus_turbo/arch/__init__.py"
            )
        prefixes, found = claims(manifest)
        errors += [f"primus_turbo/arch/{arch}.py: {e}" for e in found]
        listing[arch] = sorted(prefixes)
        aliases = {a for p in manifest.PRODUCTS for a in (p.lower(), p.lower().rstrip("x"))}
        legacy = {entry: False for entry in getattr(manifest, "LEGACY_TAGGED", ())}  # entry -> exempts a path
        for path in paths:
            if path.startswith(BUILD_PRODUCTS) or path == f"primus_turbo/arch/{arch}.py":
                continue
            names = [part for part in path.split("/")]
            tagged = any(arch in re.split(r"[_.]", part) for part in names)
            # a directory claim covers what is under it, a file claim that file only
            claimed = (
                any(path.startswith(c) if c.endswith("/") else path == c for c in prefixes)
                or arch_dir_init(path, arch, prefixes)
                or hipified_twin(path, prefixes)
            )
            if tagged and not claimed:
                errors.append(
                    f"{path}: carries the {arch} tag but primus_turbo/arch/{arch}.py does not list it"
                )
            for odd in tagged_names(path, arch):
                name = odd.rstrip("/").rpartition("/")[2]
                if odd in legacy:  # an entry is the name itself: one above it exempts nothing
                    legacy[odd] = True
                elif not path.startswith(FLYDSL_TREE):
                    errors.append(
                        f"{path}: a directory for the {arch} code is named '{arch}' "
                        f"(.../{arch}/<variant>/), not '{name}'"
                    )
                elif odd.endswith("/"):
                    errors.append(
                        f"{path}: under {FLYDSL_TREE} the {arch} code goes in a directory named '{arch}' "
                        f"(<op>/{arch}/...), not in '{name}/'"
                    )
                else:
                    errors.append(
                        f"{path}: under {FLYDSL_TREE} the {arch} code goes in a directory named '{arch}' "
                        f"(<op>/{arch}/...) and no file name carries the tag, as '{name}' does"
                    )
            if glued_tag(path, arch):
                errors.append(
                    f"{path}: '{arch}' must be a whole name segment (separated by '_', '.' or '/'), "
                    f"as in gemm/{arch}/ or attention_flydsl_{arch}_mha_impl.py"
                )
            for alias in sorted(aliases):
                if any(alias in re.split(r"[_.]", part.lower()) for part in names):
                    errors.append(f"{path}: use the gfx ID '{arch}' in paths, not the product name '{alias}'")
                    break
        errors += [
            f"primus_turbo/arch/{arch}.py: LEGACY_TAGGED: {entry} exempts nothing (an entry is one tagged "
            "name: a file by its path, a directory by its path and a slash), remove the entry"
            for entry, used in legacy.items()
            if not used
        ]
    return errors, listing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--list", action="store_true", help="print what each manifest claims")
    args = parser.parse_args(argv)
    if not all((REPO_ROOT / tree).is_dir() for tree in CHECKED_TREES):
        # e.g. next to an installed package (tools/ is installed with it, csrc/ is not): the manifests'
        # sources are not there to be checked
        print(
            f"{REPO_ROOT} is not a Primus-Turbo source tree (it lacks one of {', '.join(CHECKED_TREES)})",
            file=sys.stderr,
        )
        return 2
    errors, listing = check()
    if args.list:
        for arch, prefixes in listing.items():
            print(f"{arch}:")
            for prefix in prefixes:
                print(f"  {prefix}")
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
