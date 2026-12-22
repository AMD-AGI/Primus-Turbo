###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``python -m primus_turbo.kernels check | list``: metadata only, no GPU.

check                                  the Cell and component contracts; exit 1 on any violation
list [--operator O] [--arch A] [--json]  the Cells found, from their manifests
"""

import argparse
import json
import sys
from pathlib import Path

from . import _cell


def _shapes_text(cell):
    items = []
    for item in cell.shapes:
        items.append(
            " ".join(f"{f}={v[0]}..{v[1]}" if isinstance(v, list) else f"{f}={v}" for f, v in item.items())
        )
    return "; ".join(items)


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
                f"layout={c.layout or '-'} frameworks={','.join(c.frameworks)} owner={c.owner} "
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
