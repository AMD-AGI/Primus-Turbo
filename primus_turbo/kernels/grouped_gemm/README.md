# Grouped GEMM kernels

The kernels that compute one GEMM per group (expert) in one launch, where the length of each group is
known on the GPU only. Not here: the dense GEMM ([`gemm/`](../gemm/README.md)), and grouped GEMMs fused
with an activation, with quantization of the output or with communication; each would be an operator
of its own.

This directory is for people who write kernels. To call the grouped GEMM, see
[`docs/operators/grouped_gemm.md`](../../../docs/operators/grouped_gemm.md).

## Two families

| Family | Computes | Used for | Lengths that vary |
|---|---|---|---|
| grouped-M | `out[rows of i] = a[rows of i] @ op(b[i])` | forward, gradient of `a` | rows of the output |
| variable-K | `out[i] = a[rows of i].T @ b[rows of i]` | gradient of `b` | contraction |

They are separate contracts and separate Cells: a kernel of one can be replaced without the other.

## Layout

```text
grouped_gemm/<gfx ID>/<cell>/     # Cells written for one architecture
grouped_gemm/generic/<cell>/      # Cells whose source fits several; the manifest names them
```

The contracts the Cells implement and are judged by are the operator's:
[`dispatch/grouped_gemm/contracts/`](../../dispatch/grouped_gemm/contracts/__init__.py).

`python -m primus_turbo.kernels list --operator grouped_gemm` lists the Cells from their manifests.
Adding one edits nothing in this file.

## Contract

A Cell implements one contract, a module of
[`dispatch/grouped_gemm/contracts/`](../../dispatch/grouped_gemm/contracts/__init__.py) whose docstring says what a call
means and whose literals are its words, and names it with `harness` (by default `grouped_gemm`). The rest of the module
is the harness that judges a Cell. What decides the module:

- **the family**, as above;
- **the precision.** FP8 operands come with their scales, so their calls have more operands than those of
  bf16 / fp16; the FP8 contracts are split by the granularity of the scales (per tensor, per row, MXFP8), as the
  dense GEMM's are;
- **which offsets there are.** bf16 grouped-M has one table; MXFP8 grouped-M reads padded rows and writes tight
  ones, with a table for each; bf16 variable-K has offsets and true lengths.

What they have in common is in `_groups.py`: the splits of the rows that every check runs (balanced, ragged,
skewed, empty groups, a single group), the guarded output, the verdict per group, the timing protocol.

**Forms.** Every contract defines the forms of a call in `TAKES`: bf16 / fp16 grouped-M `cap_cu`; variable-K
`write` (overwrite or add), `out` (the dtype of the operands or fp32), `trans_c`, `cap_cu`. MXFP8 grouped-M
`operand_format` (row-major, `block16`, `b_k_blocked`, defined in `common/operand_format/mx.py`), `out`, `cap_cu`;
variable-K `operand_format` (row-major, `block16`), `write`, `out`. How the operands are stored is a form, not
another contract: the reference is formed from the row-major operands, which the harness then stores as the form
says, and a Cell names the formats it reads under `operand_format` in its manifest. A Cell has one entry,
`run`, with the arguments its contract lists for the forms it takes (`OPERANDS`, then those), and lists what
it takes beside the default under `takes` in its manifest; `bench` checks every form it lists on `FORM_SHAPES` of
its `bench.py`, and with `--record` the evidence of each is on its own. A condition on the shape in some form is
the Cell's `supports`, whose request names the form. The dispatch ([`dispatch/grouped_gemm/_cells.py`](../../dispatch/grouped_gemm/_cells.py)) tries
the wordings of a call in turn: a Cell without `trans_c` gets the operands exchanged, one that cannot store
where it may gets the call as an addition.

## Which Cell runs a call

The dispatch words a call in the terms of its contract: bf16 / fp16 in
[`dispatch/grouped_gemm/_cells.py`](../../dispatch/grouped_gemm/_cells.py), FP8 (per tensor, per row, MXFP8) in
[`dispatch/grouped_gemm/_fp8.py`](../../dispatch/grouped_gemm/_fp8.py), each from the request metadata of the
call alone, which is also its key. How Cells are then chosen, timed and pinned is the same for every
operator ([`dispatch/_cells.py`](../../dispatch/_cells.py)). A Cell is a candidate of auto-tune, and can be pinned
(`PRIMUS_TURBO_GROUPED_GEMM_BACKEND=BF16:<kernel ID>`, `FP8:<kernel ID>`), by its directory alone; its
`results.jsonl` is not read. What a backend runs when nobody asks for anything else is in
[`dispatch/grouped_gemm/policies/<arch>.py`](../../dispatch/grouped_gemm/policies/__init__.py), data only: making a
Cell the default is a line there, in a PR of its own. CK and hipBLASLt are Cells like the others (`generic/*_ck`,
`generic/*_hipblaslt`): they call the launchers the package builds at install, name the library in `requires`, and
compute a contract right on the architectures of their manifests, so the dispatch names no architecture. Without auto-tune a call is worded and checked once per kind, as the
dense GEMM's is (`CellDispatcher.dispatch`). The front end quantizes MXFP8 operands before the call, so it asks first how the Cells that will run read them:
`mxfp8_operand_format`, `mxfp8_reads_k_blocked` and `adds_mx_into` of `dispatch/grouped_gemm/_fp8.py` answer from the manifest of
the Cell that the pin or the default names.

## Configurations

A Cell with tuned shapes keeps its table and the rule that resolves a shape to a row in
`src/config.py`, and names `explain: src/config.py:explain` in its manifest. The rule is the Cell's:
an exact row, the nearest measured rows per group (`m // g`), the conditions under which a row
applies, and what runs when none does. One implementation serves every workload; a new workload
adds rows, not a kernel. `python -m primus_turbo.kernels explain <kernel id> g=.. m=.. n=.. k=..`
prints the row and the launch configuration; with `m=FIRST:LAST` it prints where they change.

## Developing and validating

Start with the [kernel-develop](../../../agent/skills/kernel-develop/SKILL.md) skill and the
[rules](../README.md#rules). Use an existing Cell of the same family (grouped-M or variable-K)
as a reference. To validate the new Cell on its target architecture:

```bash
python -m primus_turbo.kernels check
python -m primus_turbo.kernels test  grouped_gemm/<arch>/<cell>
python -m primus_turbo.kernels run   grouped_gemm/<arch>/<cell> g=32 m=16384 n=6144 k=6144 --bench   # one shape
python -m primus_turbo.kernels bench grouped_gemm/<arch>/<cell> --record    # nothing else on the GPU
python -m primus_turbo.kernels evidence grouped_gemm/<arch>/<cell>
```
