###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``python -m primus_turbo.kernels check | list | evidence | build``: no GPU is used.

check                                  the Cell and component contracts; exit 1 on any violation
list [--operator O] [--arch A] [--json]  the Cells found, from their manifests
evidence [KERNEL_ID ...]                 what each Cell has on record for its current source; exit 1
                                         when an active Cell lacks correctness evidence
build [KERNEL_ID ...] [--force]          compile the native code of the named Cells (default: every
                                         Cell with a build step) into the build cache
"""

import argparse
import json
import sys
from pathlib import Path

from . import _build, _cell


def _shapes_text(cell):
    items = []
    for item in cell.shapes:
        items.append(
            " ".join(f"{f}={v[0]}..{v[1]}" if isinstance(v, list) else f"{f}={v}" for f, v in item.items())
        )
    return "; ".join(items)


def _build_command(args) -> int:
    if args.kernel_id:
        cells = [_cell.by_id(kernel_id, args.root) for kernel_id in args.kernel_id]
    else:
        cells = [c for c in _cell.discover(args.root)[0] if _build.steps(c)]
    failed = 0
    for cell in cells:
        try:
            into = cell.path / _build.PREBUILT if args.into_package else None
            print(f"{cell.kernel_id}: {_build.build(cell, force=args.force, into=into)}")
        except _build.BuildError as e:
            failed += 1
            print(e, file=sys.stderr)
    print(f"{len(cells) - failed} built, {failed} failed")
    return 1 if failed else 0


def _evidence_command(args) -> int:
    from primus_turbo.kernels import _records as records

    cells = [_cell.by_id(k, args.root) for k in args.kernel_id] or _cell.discover(args.root)[0]
    lacking = 0
    for cell in cells:
        try:
            states = records.evidence(cell)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            states = {("results.jsonl", type(e).__name__): "unreadable"}
        ok = set(states.values()) == {"pass"}
        lacking += not ok and cell.status == "active"
        text = "  ".join(f"{' '.join(filter(None, claim))}={state}" for claim, state in states.items())
        print(f"{'ok     ' if ok else 'LACKING'} {cell.kernel_id}  {text}")
    print(
        f"{len(cells) - lacking} of {len(cells)} Cell(s) with correctness evidence for their current source"
    )
    return 1 if lacking else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m primus_turbo.kernels", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--root", type=Path, default=_cell.PACKAGE_ROOT, help="the primus_turbo package directory"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="verify every Cell and component")
    listing = commands.add_parser("list", help="list the Cells")
    listing.add_argument("--operator")
    listing.add_argument("--arch")
    listing.add_argument("--json", action="store_true")
    showing = commands.add_parser("evidence", help="correctness records against the current source")
    showing.add_argument("kernel_id", nargs="*")
    building = commands.add_parser("build", help="compile the native code of Cells")
    building.add_argument("kernel_id", nargs="*")
    building.add_argument("--force", action="store_true", help="rebuild even when the cache is current")
    building.add_argument(
        "--into-package", action="store_true", help="write to <cell>/_built, to ship the build"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            errors = _cell.check(args.root)
            for error in errors:
                print(error, file=sys.stderr)
            cells = len(_cell.discover(args.root)[0])
            print(
                f"{cells} valid Cell(s), {len(_cell.component_paths(args.root))} component(s), {len(errors)} error(s)"
            )
            return 1 if errors else 0
        if args.command == "build":
            return _build_command(args)
        if args.command == "evidence":
            return _evidence_command(args)
        cells, errors = _cell.discover(args.root, args.operator, args.arch)
    except (_cell.CellError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    if args.json:
        print(
            json.dumps(
                [{"kernel_id": c.kernel_id, **c.manifest} for c in cells],
                indent=2,
                sort_keys=True,
                default=str,
            )
        )
    else:
        for c in cells:
            archs = f" archs={','.join(c.archs)}" if c.arch == _cell.GENERIC else ""
            print(
                f"{c.kernel_id}{archs}  backend={c.backend} precision={','.join(c.precisions)} "
                f"layout={','.join(c.layouts) or '-'} frameworks={','.join(c.frameworks)} owner={c.owner} "
                f"status={c.status}"
            )
            print(f"    shapes (prefilter): {_shapes_text(c)}")
            for name, ref in c.entries.items():
                print(f"    {name}: {ref} (abi {c.abis[name]})")
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
