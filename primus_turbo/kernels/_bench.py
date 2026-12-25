###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The one benchmark driver of every Cell: a Cell's ``benchmark/bench.py`` is data, this runs it.

    python -m primus_turbo.kernels bench KERNEL_ID [--record] [--layout L] [--precision P]
    python -m primus_turbo.kernels.<operator>.<arch>.<cell>.benchmark.bench [the same options]

First the evidence every Cell of the harness owes: for each layout, precision and form of a call it takes, the
Cell is checked on the shapes the harness requires (``REQUIRED``, and ``REQUIRED_FORMS`` for every form but the
first), a shape it does not take being recorded as that. Then, in its first form, for each layout, precision and
shape of the ``bench.py`` it is checked against the reference of the harness, the baselines are checked the same
way (one that is wrong is not a baseline), and all are timed in one interleaved run, by the protocol of the
harness. ``--record`` appends the validate and the bench records to the Cell's ``results.jsonl``. The run has the
GPU to itself (``_gpu_lease``): it waits for another measurement on it to end, and does not start on a GPU that
something else uses.

What a ``bench.py`` defines:

    SHAPES                  required: what is timed, tuples in the order of the harness's FIELDS
    BASELINES               {name: fn} with the kernel signature of the harness, or
    baselines(layout[, shape])   a function that returns that dict
    LAYOUTS, PRECISIONS     default: those of the manifest
    CHECK_ONLY_PRECISIONS, CHECK_ONLY_SHAPES   more precisions that are checked, not timed, on these shapes
    CHECK_BASELINES         False for baselines that are not held to the reference
    BASELINE_MAY_FAIL       names of the harness's cases a baseline is allowed to fail
    SKIP_UNSUPPORTED        True: a shape the Cell's ``supports`` refuses is left out, not an error
    FORM_SHAPES             more shapes than the harness requires on which the forms after the first are checked,
                            not timed: those a form needs that the Cell takes for some shapes only. Where the
                            harness requires none, all of them; default: SHAPES
    reset()                 called before each use of the baselines (state a baseline caches)

and ends with ``if __name__ == "__main__": _bench.main(__file__)``.
"""

import argparse
import importlib
import sys
from pathlib import Path

from . import _build, _cell, _gpu_lease

LIBRARIES = ("flydsl", "triton", "origami")


def baselines_of(module, layout, shape):
    """The baselines of a ``bench.py`` for one layout and shape."""
    fixed = getattr(module, "BASELINES", None)
    if fixed is not None:
        return dict(fixed)
    make = getattr(module, "baselines", None)
    if make is None:
        return {}
    return make(*(layout, shape)[: make.__code__.co_argcount])


def _module(cell):
    path = Path(cell.manifest["benchmarks"][0]).with_suffix("")
    return importlib.import_module(".".join((cell.module, *path.parts)))


def run(
    cell,
    record=False,
    layouts=None,
    precisions=None,
    command=None,
    wait=_gpu_lease.BENCH_WAIT_S,
    allow_busy=False,
) -> int:
    """Run the benchmark of ``cell`` alone on the current GPU; 1 if the Cell failed a correctness check."""
    import torch

    with _gpu_lease.measuring(torch.cuda.current_device(), wait, allow_busy) as load:
        return _run(cell, record, layouts, precisions, command, load)


def _run(cell, record, layouts, precisions, command, load) -> int:
    import torch

    import primus_turbo.pytorch  # noqa: F401  the libraries and kernels that baselines call
    from primus_turbo.kernels import _records as records

    module = _module(cell)
    harness = importlib.import_module(_cell.harness_module(cell.operator, cell.harness))
    environment = {**records.environment(libraries=LIBRARIES), "gpu_busy_percent": load}
    if environment["arch"] not in cell.archs:
        sys.exit(f"{cell.kernel_id} runs on {', '.join(cell.archs)}; this GPU is {environment['arch']}")
    layouts = layouts or getattr(module, "LAYOUTS", None) or cell.layouts or [None]
    precisions = precisions or getattr(module, "PRECISIONS", None) or cell.precisions
    more = getattr(module, "CHECK_ONLY_PRECISIONS", ())
    more_shapes = {tuple(s) for s in getattr(module, "CHECK_ONLY_SHAPES", ())}
    may_fail = set(getattr(module, "BASELINE_MAY_FAIL", ()))
    reset = getattr(module, "reset", lambda: None)
    first = first_form(cell, harness)  # the form that is timed
    form, tag = {"form": dict(first)} if first else {}, {"form": _cell.form_name(first)} if first else {}
    print(f"{cell.kernel_id} on {environment['gpu']} ({environment['arch']}), {environment['versions']}")
    print(f"protocol {harness.PROTOCOL['name']}; median ns per call, and TFLOP/s")
    failed = False

    def validated(shape, verdict, **extra):
        if record:
            extra = {"command": command, **extra}
            records.append(cell.path, "validate", cell.kernel_id, shape, verdict, environment, **extra)

    for layout in layouts:
        entry = _build.entry(cell, layout)
        for precision in (*precisions, *(p for p in more if p not in precisions)):
            failed |= _check_required(cell, module, harness, entry, layout, precision, validated)
        for precision in precisions:
            for dims in module.SHAPES:
                shape = dict(zip(harness.FIELDS, dims))
                what = f"{layout} {precision} {'x'.join(map(str, dims))}"
                extra = {"layout": layout, "precision": precision, **tag}
                if getattr(module, "SKIP_UNSUPPORTED", False) and not harness.supported(
                    cell, harness.request(shape, layout, precision, **form)
                ):
                    continue
                verdict = harness.check(entry, shape, layout, precision, **form)
                validated(shape, verdict, **extra)
                for other in more if tuple(dims) in more_shapes else ():
                    checked = harness.check(entry, shape, layout, other, **form)
                    validated(shape, checked, **{**extra, "precision": other})
                    if checked["status"] != "pass":
                        failed = True
                        print(f"{what} {other}: FAILED the correctness check: {checked}")
                if verdict["status"] != "pass":
                    failed = True
                    print(f"{what}: FAILED the correctness check, not timed: {verdict}")
                    continue
                others = baselines_of(module, layout, shape)
                if getattr(module, "CHECK_BASELINES", True):
                    for name, fn in others.items():
                        reset()
                        checked = harness.check(fn, shape, layout, precision, **form)
                        if checked["status"] != "pass" and not (
                            may_fail and set(checked.get("failed", "?")) <= may_fail
                        ):
                            sys.exit(f"baseline {name} failed the correctness check on {what}")
                reset()
                stats = harness.bench({"cell": entry, **others}, shape, layout, precision, **form)
                if record:
                    extra.update(command=command, protocol=harness.PROTOCOL["name"])
                    records.append(cell.path, "bench", cell.kernel_id, shape, stats, environment, **extra)
                times = "  ".join(
                    f"{name} {s['median_ns']:>10d} ns {harness.flops(shape) / s['median_ns'] / 1e3:7.1f}"
                    for name, s in stats.items()
                )
                snr = verdict.get("metrics", {}).get("snr_db")
                snr = "" if snr is None else f"snr {float(snr):5.1f} dB  "
                print(f"{what:>44s}  {snr}{times}", flush=True)
                torch.cuda.empty_cache()
    return 1 if failed else 0


def first_form(cell, harness):
    """The ``(field, value)`` pairs in which the form of a call that a Cell's benchmark times, the first it takes, differs
    from the default one of its harness."""
    return _cell.not_default(_cell.forms(cell)[0], getattr(harness, "TAKES", None))


def required_shapes(cell, module, harness):
    """``[(pairs of a form, its shapes)]`` for every form a Cell claims: what its evidence has to be on."""
    known, required = getattr(harness, "TAKES", None), []
    of_forms = [*getattr(harness, "REQUIRED_FORMS", ())]
    more = getattr(module, "FORM_SHAPES", () if of_forms else module.SHAPES)
    of_forms += [dims for dims in more if dims not in of_forms]
    for i, form in enumerate(_cell.forms(cell)):
        shapes = of_forms if i else [*getattr(harness, "REQUIRED", ())]
        required.append((_cell.not_default(form, known), shapes))
    return required


def why_unsupported(cell, harness, shape, layout, precision, form):
    """Why a Cell does not take a shape in a form, or None when it does."""
    try:
        request = harness.request(shape, layout, precision, **form)
    except ValueError as e:  # not a call of the contract in this form
        return str(e)
    return (
        None if harness.supported(cell, request) else "outside its shapes or refused by its supports function"
    )


def _check_required(cell, module, harness, entry, layout, precision, validated) -> bool:
    """Check every form of a call on the shapes the harness requires; whether one failed."""
    failed = False
    for pairs, shapes in required_shapes(cell, module, harness):
        name, form, checked = _cell.form_name(pairs), {"form": dict(pairs)} if pairs else {}, 0
        extra = {"layout": layout, "precision": precision, **({"form": name} if name else {})}
        if not shapes:  # the harness requires none of the form that is timed
            continue
        for dims in shapes:
            shape = dict(zip(harness.FIELDS, dims))
            why = why_unsupported(cell, harness, shape, layout, precision, form)
            if why is not None:
                from primus_turbo.kernels import _records as records

                validated(shape, {"status": records.UNSUPPORTED, "why": why}, **extra)
                continue
            verdict = harness.check(entry, shape, layout, precision, **form)
            checked += 1
            validated(shape, verdict, **extra)
            if verdict["status"] != "pass":
                failed = True
                print(f"{layout} {precision} {'x'.join(map(str, dims))} {name}: FAILED: {verdict}")
        if name and not checked and dict(pairs) != dict(first_form(cell, harness)):
            failed = True
            print(
                f"{layout} {precision} {name}: the Cell takes no required shape in this form: add one to FORM_SHAPES"
            )
        else:
            print(
                f"{layout} {precision} {name or 'default form'}: checked on {checked} required shape(s)",
                flush=True,
            )
    return failed


def main(file, argv=None):
    """The command line of a Cell's ``benchmark/bench.py``, given its ``__file__``."""
    cell_dir = Path(file).resolve().parents[1]
    cell = _cell.load(cell_dir, cell_dir.parents[3])
    parser = argparse.ArgumentParser(description=f"Benchmark of {cell.kernel_id} with its harness.")
    add_arguments(parser)
    args = parser.parse_args(argv)
    module = ".".join((cell.module, *Path(cell.manifest["benchmarks"][0]).with_suffix("").parts))
    command = " ".join([f"python -m {module}", *(sys.argv[1:] if argv is None else argv)])
    sys.exit(run(cell, args.record, args.layout, args.precision, command, args.wait, args.allow_busy))


def add_arguments(parser):
    parser.add_argument("--record", action="store_true", help="append the results to results.jsonl")
    parser.add_argument("--layout", action="append", help="default: those of the benchmark")
    parser.add_argument("--precision", action="append", help="default: those of the benchmark")
    add_gpu_arguments(parser)


def add_gpu_arguments(parser):
    parser.add_argument(
        "--wait",
        type=float,
        default=_gpu_lease.BENCH_WAIT_S,
        metavar="SECONDS",
        help="how long to wait for another measurement on this GPU to end (default: %(default)g)",
    )
    parser.add_argument(
        "--allow-busy", action="store_true", help="time on a GPU that something else uses; the records say so"
    )
