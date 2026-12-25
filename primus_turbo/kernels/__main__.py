###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``python -m primus_turbo.kernels``: every step of working on a Cell. ``test``, ``run`` and ``bench`` use a GPU.

new OPERATOR/ARCH/CELL --harness H --backend B --owner TEAM
                                         the files of a new Cell, to fill in
check                                  the Cell and component contracts; exit 1 on any violation
list [--operator O] [--arch A] [--json]  the Cells found, from their manifests
evidence [KERNEL_ID ...]                 what each Cell has on record for its current source; exit 1
                                         when an active Cell lacks correctness evidence
explain KERNEL_ID FIELD=VALUE ...        the configuration a Cell runs for a shape and the tuned row or
                                         rule it is from; with one FIELD=FIRST:LAST, where that changes
test [KERNEL_ID ...] [-- PYTEST ARGS]     the tests of the named Cells (default: every Cell; those of
                                         another GPU skip themselves)
run KERNEL_ID FIELD=VALUE ... [--bench]  check one shape against the reference and, with --bench, time it
                                         beside the baselines of the Cell's benchmark; exit 1 on a failure
bench KERNEL_ID [--record]               the Cell's benchmark: every shape of its benchmark/bench.py, checked
                                         and timed beside its baselines; --record appends to results.jsonl.
                                         It and run --bench wait for other benchmarks on the GPU (--wait
                                         SECONDS) and refuse a GPU in use (--allow-busy)
build [KERNEL_ID ...] [--force]          compile the native code of the named Cells (default: every
                                         Cell with a build step) into the build cache
"""

import argparse
import json
import sys
from pathlib import Path

from . import _bench, _build, _cell, _new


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


def _claims_text(states, verbose):
    """The claims of a Cell and their states; of one with many, how many there are and the ones that lack."""
    text = [f"{' '.join(filter(None, claim))}={state}" for claim, state in states.items()]
    if verbose or len(text) <= 12:
        return "  ".join(text)
    lacking = [t for t, state in zip(text, states.values()) if state != "pass"]
    counts = {state: list(states.values()).count(state) for state in dict.fromkeys(states.values())}
    head = f"{len(text)} claims: " + ", ".join(f"{n} {state}" for state, n in counts.items())
    return "  ".join([head, *lacking[:4], *(["..."] if len(lacking) > 4 else [])])


def _evidence_command(args) -> int:
    from primus_turbo.kernels import _records as records

    cells = [_cell.by_id(k, args.root) for k in args.kernel_id] or _cell.discover(args.root)[0]
    lacking = 0
    for cell in cells:
        complete = True
        for arch in cell.archs:  # a generic Cell owes evidence on each of its architectures
            try:
                states = records.evidence(cell, arch)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                states = {("results.jsonl", type(e).__name__): "unreadable"}
            ok = set(states.values()) == {"pass"}
            complete &= ok
            where = f" on {arch}" if cell.arch == _cell.GENERIC else ""
            print(
                f"{'ok     ' if ok else 'LACKING'} {cell.kernel_id}{where}  {_claims_text(states, args.verbose)}"
            )
        lacking += not complete and cell.status == "active"
    print(
        f"{len(cells) - lacking} of {len(cells)} Cell(s) with correctness evidence for their current source"
    )
    return 1 if lacking else 0


def _shape(cell, items):
    """``(shape, the field given as a range or None, that range)`` from ``FIELD=VALUE`` and ``FIELD=FIRST:LAST``."""
    fields = sorted({f for item in cell.shapes for f in item})
    given = dict(item.partition("=")[::2] for item in items)
    if sorted(given) != fields:
        raise _cell.CellError(f"{cell.kernel_id}: give {' '.join(f'{f}=...' for f in fields)}")
    ranges = [f for f, v in given.items() if ":" in v]
    if len(ranges) > 1:
        raise _cell.CellError("one field at most is a range")
    try:
        shape = {f: int(v) for f, v in given.items() if f not in ranges}
        if not ranges:
            return shape, None, None
        first, last = map(int, given[ranges[0]].split(":"))
    except ValueError as e:
        raise _cell.CellError(f"FIELD=VALUE or FIELD=FIRST:LAST, in integers: {e}") from e
    return shape, ranges[0], range(first, last + 1)


def _pick(name, given, claimed):
    """The value of --layout or --precision: the Cell's own when it claims one."""
    if given is None and len(claimed) > 1:
        return claimed[0]
    if given is not None and given not in claimed:
        raise _cell.CellError(f"--{name} is one of {', '.join(claimed)}")
    return given or (claimed[0] if claimed else None)


def _form(cell, harness, given):
    """The form that ``--form FIELD=VALUE ...`` names, a flag by its name alone, as ``(field, value)`` pairs; by default
    the first the Cell takes, which its benchmark times."""
    if not given:
        return _bench.first_form(cell, harness)
    known = getattr(harness, "TAKES", None)
    of_name = {_cell.form_name(_cell.not_default(form, known)): form for form in _cell.forms(cell)}
    wanted = {item: None for item in given}
    for name, form in of_name.items():
        if dict.fromkeys(name.split()) == wanted:
            return _cell.not_default(form, known)
    raise _cell.CellError(f"--form is one of: {'; '.join(name or '(none)' for name in of_name)}")


def _config_text(explained, since=None):
    """``explained`` as text; ``since``: that of the first value of the range it stands for."""
    first = since or explained
    head = "  ".join(
        f"{k}: {v}" if first[k] == v else f"{k}: {first[k]}..{v}"
        for k, v in explained.items()
        if k != "config"
    )
    return head + "\n    " + " ".join(f"{k}={v}" for k, v in explained["config"].items())


def _explain_command(args) -> int:
    cell = _cell.by_id(args.kernel_id, args.root)
    explain = _build.explain(cell)
    if explain is None:
        print(f"{cell.kernel_id} declares no explain: one configuration, or one it tunes at run time")
        return 1
    shape, field, values = _shape(cell, args.shape)
    options = {"accumulate": True} if args.accumulate else {}
    precision = _pick("precision", args.precision, cell.precisions)
    if field is None:
        print(f"{cell.kernel_id}  {_config_text(explain(shape, precision, **options))}")
        return 0
    start, since, last = values.start, None, None
    for value in values:
        now = explain({**shape, field: value}, precision, **options)
        if last is not None and (now["source"], now["config"]) != (last["source"], last["config"]):
            print(f"{field}={start}..{value - 1}  {_config_text(last, since)}")
            start, since = value, None
        last, since = now, since or now
    print(f"{field}={start}..{values.stop - 1}  {_config_text(last, since)}")
    return 0


def _run_command(args) -> int:
    if not args.bench:
        return _run_shape(args)
    import torch

    from . import _gpu_lease

    with _gpu_lease.measuring(torch.cuda.current_device(), args.wait, args.allow_busy) as load:
        return _run_shape(args, load)


def _run_shape(args, load=None) -> int:
    import importlib

    import primus_turbo.pytorch  # noqa: F401  the libraries and kernels that baselines call
    from primus_turbo.kernels import _records as records

    cell = _cell.by_id(args.kernel_id, args.root)
    shape, field, _ = _shape(cell, args.shape)
    if field is not None:
        raise _cell.CellError("run takes one shape")
    layout, precision = (
        _pick("layout", args.layout, cell.layouts),
        _pick("precision", args.precision, cell.precisions),
    )
    environment = records.environment(libraries=("flydsl", "triton"))
    if args.bench:
        environment["gpu_busy_percent"] = load
    if environment["arch"] not in cell.archs:
        raise _cell.CellError(f"{cell.kernel_id} runs on {cell.archs}; this GPU is {environment['arch']}")
    harness = importlib.import_module(_cell.harness_module(cell.operator, cell.harness))
    pairs = _form(cell, harness, args.form)
    form = {"form": dict(pairs)} if pairs else {}
    why = _bench.why_unsupported(cell, harness, shape, layout, precision, form)
    if why is not None:
        raise _cell.CellError(f"{cell.kernel_id} does not take {shape} {layout} {precision}: {why}")
    entry = _build.entry(cell, layout)
    explain = _build.explain(cell)
    explained = explain(shape, precision) if explain else None
    print(f"{cell.kernel_id}  {layout} {precision}  source {records.source_hash(cell.path, cell.root)[:12]}")
    if explained:
        print(_config_text(explained))
    verdict = harness.check(entry, shape, layout, precision, **form)
    print(f"check: {verdict['status']}  {json.dumps(verdict['metrics'], default=str)}")
    if verdict["status"] != "pass":
        print(json.dumps(verdict, default=str), file=sys.stderr)
        return 1
    extra = {"layout": layout, "precision": precision, "explained": explained}
    extra.update({"form": _cell.form_name(pairs)} if pairs else {})
    command = f"python -m primus_turbo.kernels {' '.join(args.argv)}"
    if args.record:
        records.append(cell.path, "validate", cell.kernel_id, shape, verdict, environment, command, **extra)
    if args.bench:
        baselines = _bench.baselines_of(_bench._module(cell), layout, shape)
        stats = harness.bench({"cell": entry, **baselines}, shape, layout, precision, **form)
        for name, s in stats.items():
            print(f"bench: {name:20s} {s['median_ns'] / 1e3:10.1f} us")
        if args.record:
            extra["protocol"] = harness.PROTOCOL["name"]
            records.append(cell.path, "bench", cell.kernel_id, shape, stats, environment, command, **extra)
    return 0


def _test_command(args) -> int:
    import subprocess

    cells = [_cell.by_id(k, args.root) for k in args.kernel_id] or _cell.discover(args.root)[0]
    paths = [str(cell.path) for cell in cells]
    command = [sys.executable, "-m", "pytest", "--import-mode=importlib", "-q", *paths, *args.pytest_args]
    return subprocess.call(command)


def _new_command(args) -> int:
    path = _new.create(
        args.root, args.kernel_id, args.harness, args.backend, args.owner, args.layout, args.precision
    )
    print(f"{path}: fill in every TODO, then")
    for step in ("check", f"test {args.kernel_id}", f"bench {args.kernel_id} --record", "evidence"):
        print(f"    python -m primus_turbo.kernels {step}")
    return 0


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
    showing.add_argument("-v", "--verbose", action="store_true", help="every claim, however many")
    building = commands.add_parser("build", help="compile the native code of Cells")
    building.add_argument("kernel_id", nargs="*")
    building.add_argument(
        "--force", action="store_true", help="build again and use that build; the one before stays on disk"
    )
    building.add_argument(
        "--into-package", action="store_true", help="write to <cell>/_built, to ship the build"
    )
    for name, what in (("explain", "which configuration a shape runs"), ("run", "check and time one shape")):
        one = commands.add_parser(name, help=what)
        one.add_argument("kernel_id")
        one.add_argument("shape", nargs="+", metavar="FIELD=VALUE", help="the fields of the Cell's shapes")
        one.add_argument("--precision", help="default: the first the Cell claims")
        if name == "explain":
            one.add_argument("--accumulate", action="store_true", help="a call that adds to out")
        else:
            one.add_argument("--layout", help="default: the first the Cell claims")
            one.add_argument(
                "--form",
                nargs="+",
                metavar="FIELD=VALUE",
                help="as evidence names it, e.g. write=add trans_c",
            )
            one.add_argument("--bench", action="store_true", help="time it beside the baselines")
            _bench.add_gpu_arguments(one)
            one.add_argument("--record", action="store_true", help="append to the Cell's results.jsonl")
    testing = commands.add_parser("test", help="the tests of Cells")
    testing.add_argument("kernel_id", nargs="*")
    benching = commands.add_parser("bench", help="the benchmark of a Cell")
    benching.add_argument("kernel_id")
    _bench.add_arguments(benching)
    making = commands.add_parser("new", help="the files of a new Cell")
    making.add_argument("kernel_id", metavar="OPERATOR/ARCH/CELL")
    making.add_argument("--harness", required=True, help="a module of the operator's _harness/")
    making.add_argument("--backend", required=True, help="flydsl, triton, hip, ...")
    making.add_argument("--owner", required=True, help="the team that maintains it, for example llm-team")
    making.add_argument("--layout", help="default: the first of the harness")
    making.add_argument("--precision", action="append", help="default: the first of the harness")
    argv = sys.argv[1:] if argv is None else list(argv)
    argv, _, pytest_args = (
        (argv[: argv.index("--")], None, argv[argv.index("--") + 1 :]) if "--" in argv else (argv, None, [])
    )
    args = parser.parse_args(argv)
    args.pytest_args = pytest_args
    args.argv = argv
    try:
        if args.command == "explain":
            return _explain_command(args)
        if args.command == "run":
            return _run_command(args)
        if args.command == "test":
            return _test_command(args)
        if args.command == "new":
            return _new_command(args)
        if args.command == "bench":
            cell = _cell.by_id(args.kernel_id, args.root)
            command = f"python -m primus_turbo.kernels {' '.join(args.argv)}"
            return _bench.run(
                cell, args.record, args.layout, args.precision, command, args.wait, args.allow_busy
            )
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
