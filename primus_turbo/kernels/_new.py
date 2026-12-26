###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``python -m primus_turbo.kernels new OPERATOR/ARCH/CELL --harness H --backend B --owner TEAM``: the files of a new Cell.

What it writes passes ``check`` and fails its own test until ``src/entry.py`` computes something:
the manifest with the fields of the harness, an entry that raises, a ``supports`` that takes
everything, a test and a benchmark that run on the shapes listed in them. Every ``TODO`` in them is
a decision of the author; nothing else of the repository has to change for the Cell to be found.
"""

import textwrap
from pathlib import Path

from . import _cell

HEADER = (
    "#" * 79
    + "\n# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.\n#\n"
    + "# See LICENSE for license information.\n"
    + "#" * 79
    + "\n\n"
)


def _text(text):
    return HEADER + textwrap.dedent(text).lstrip("\n")


def files(kernel_id, harness, backend, owner, layout, precisions, constants):
    """``{relative path: text}`` of a new Cell; ``constants`` are those of the harness."""
    operator, arch, name = kernel_id.split("/")
    fields, operands = constants["FIELDS"], constants.get("OPERANDS")
    # a harness that states its operands names the entry, run, and its parameters (_cell._signature_errors)
    function = _cell.ENTRY if operands else f"{operator}_{layout.lower()}" if layout else operator
    parameters = ", ".join(operands) if operands else "*operands"
    shape = ", ".join(f"{f}: [1, 16384]" for f in fields)
    module = f"{_cell.PACKAGE}.{_cell.KERNELS}.{operator}"
    manifest = f"""\
        operator: {operator}
        harness: {harness}
        arch: {arch}
        backend: {backend}
        precision: [{", ".join(precisions)}]
        frameworks: [pytorch]
        abi: python
        """
    manifest = textwrap.dedent(manifest)
    if layout:
        manifest += f"layout: {layout}\n"
    manifest += textwrap.dedent(f"""\
        shapes:
          - {{{shape}}}   # TODO: the ranges this Cell is validated for
        contract: >-
          TODO: {function}({parameters}), the entry of {operator}/_harness/{harness}.py: what the
          operands are, what is written, what is refused (ValueError) and what a first call costs.
        entry: src/entry.py:{function}
        supports: src/supports.py:supports
        owner: {owner}
        tests: [tests/test_correctness.py]
        benchmarks: [benchmark/bench.py]
        description: >-
          TODO: the algorithm in two lines, and which public call runs this Cell in production.
        """)
    entry = f'''
        """TODO: what this Cell computes and how. The entry checks its operands and launches the kernel."""


        def {function}({parameters}):
            """The entry of ``{operator}/_harness/{harness}.py``: the operands, then ``out``.
            Raises ValueError, writing nothing, for a call outside the contract."""
            raise NotImplementedError("{kernel_id} computes nothing yet")
        '''
    supports = '''
        """Which requests inside the declared shapes this Cell executes. Pure: no framework, no GPU."""


        def supports(request) -> bool:
            return request["contiguous"]  # TODO: the limits the manifest's shapes cannot express
        '''
    dims = ", ".join(fields)
    test = f'''
        """Correctness of {kernel_id} against its harness.

            python -m primus_turbo.kernels test {kernel_id}

        Needs one {arch} GPU; skipped with the reason otherwise.
        """

        import pytest

        torch = pytest.importorskip("torch")

        from primus_turbo import kernels  # noqa: E402
        from primus_turbo.kernels import _records as records  # noqa: E402
        from {module}._harness import {harness} as harness  # noqa: E402

        CELL = kernels.by_id("{kernel_id}")
        if not torch.cuda.is_available() or records.environment()["arch"] not in CELL.archs:
            pytest.skip(f"needs one of {{CELL.archs}}", allow_module_level=True)

        SHAPES = [  # ({dims})  TODO: the ends of the claimed ranges, around the tiles, what consumers use
            ({", ".join("256" for _ in fields)}),
        ]


        @pytest.mark.parametrize("precision", CELL.precisions)
        @pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
        def test_matches_the_reference(shape, precision):
            entry = kernels.entry(CELL.kernel_id)
            result = harness.check(entry, dict(zip(harness.FIELDS, shape)), {chr(34)}{layout}{chr(34)}, precision)
            assert result["status"] == "pass", result
        '''
    bench = f'''
        """Benchmark of {kernel_id}: the shapes and baselines; ``primus_turbo/kernels/_bench.py`` runs them.

            python -m primus_turbo.kernels bench {kernel_id} [--record]
        """

        from primus_turbo.kernels import _bench

        SHAPES = [  # ({dims})  TODO: the shapes of the workloads this Cell is for
            ({", ".join("4096" for _ in fields)}),
        ]

        # TODO: {{name: fn}} with the kernel signature of the harness: what this Cell must beat
        BASELINES = {{}}

        if __name__ == "__main__":
            _bench.main(__file__)
        '''
    return {
        "manifest.yaml": manifest,
        "src/entry.py": _text(entry),
        "src/supports.py": _text(supports),
        "tests/test_correctness.py": _text(test),
        "benchmark/bench.py": _text(bench),
    }


def create(root, kernel_id, harness, backend, owner, layout=None, precisions=None):
    """Write a new Cell under ``root`` and return its directory."""
    parts = kernel_id.split("/")
    if len(parts) != 3:
        raise _cell.CellError("a kernel ID is OPERATOR/ARCH/CELL")
    operator = parts[0]
    constants, error = _cell.harness_constants(root, operator, harness)
    if constants is None:
        have = sorted(p.stem for p in _cell.harness_path(root, operator, "x").parent.glob("[a-z]*.py"))
        raise _cell.CellError(error or f"{operator} has no harness {harness!r}; it has {have or 'none'}")
    layouts, known = constants.get("LAYOUTS") or [], constants.get("PRECISIONS") or []
    layout = layout or (layouts[0] if layouts else None)
    precisions = precisions or known[:1]
    if (layouts and layout not in layouts) or not set(precisions) <= set(known):
        raise _cell.CellError(f"harness {harness} has layouts {layouts} and precisions {known}")
    path = Path(root) / _cell.KERNELS / kernel_id
    if path.exists():
        raise _cell.CellError(f"{path} exists")
    for name, text in files(kernel_id, harness, backend, owner, layout, precisions, constants).items():
        (path / name).parent.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text, encoding="utf-8")
    return path
