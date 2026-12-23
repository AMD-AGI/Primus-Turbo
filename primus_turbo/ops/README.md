# Operator harnesses

**Internal.** This is how Kernel Cells are tested, timed and called by the dispatcher. It is not an
API for users: the public operators are `primus_turbo.pytorch.ops`.

A harness is what all [Kernel Cells](../kernels/README.md) of one operator have in common. It lives
in one module, `primus_turbo/ops/<operator>.py`, and defines:

| | In the module | Used for |
|---|---|---|
| Shape fields | `FIELDS` | the keys of `shapes` in every manifest of the operator |
| Operand layouts | `LAYOUTS` | the values `layout` may take, and the operand shapes of each |
| Precisions | `PRECISIONS`, `TOLERANCE` | the values `precision` may take, and the bounds of each |
| Kernel signature | the module docstring | what `entry` is called with |
| Reference | `reference(...)` | the result every kernel is compared with; shares no code with any kernel |
| Correctness | `check(fn, shape, ...)` | one verdict, the same for every Cell |
| Timing | `PROTOCOL`, `bench(fns, shape, ...)` | times in one interleaved run, which is what makes them comparable |

A Cell's tests call `check` on the shapes it claims, and its benchmark calls `check` and then
`bench` with the Cell and its baselines. A Cell therefore no longer decides by itself what correct
means or how time is measured. It still owns everything specific to it: which shapes it tests, the
conditions of its contract the harness does not cover (operands that are views, what it refuses),
and which baselines it is compared with.

`python -m primus_turbo.kernels check` reads `FIELDS`, `LAYOUTS` and `PRECISIONS` from the source of
the harness, without importing it, and reports a Cell of that operator whose manifest uses other
shape fields, another layout or a precision the harness does not define. The constants are
therefore literals. An operator without a harness is only held to what its Cells agree on (the
same shape fields).

[`records.py`](records.py) writes the lines of a Cell's `results.jsonl`: `append(...)` adds one
record with the kernel ID, a hash of the Cell's `manifest.yaml`, `src/` and components, a hash of
the harness, the commit, the command, the shape, the environment and what the harness returned.
`evidence(cell)` reads them back: which of a Cell's claims passed with the source and the harness
as they are now. A claim (a layout and precision) passes when it has `validate` records of the
current source and harness and the latest one of every shape passed; older records are history.
`PRIMUS_TURBO_KERNEL_CELLS=1` leaves out a Cell with a claim that does not pass.

**An edit to a harness makes the evidence of every Cell it judges stale**, and one to `gemm.py`
that of every GEMM Cell, because the other three import it. The PR records those Cells again.

## Rules

- **One harness per contract, for all teams.** An operator directory under `kernels/` is a kernel
  family (`gemm`); a harness is one signature of it (`gemm`, `gemm_fp8_tensorwise`,
  `gemm_fp8_rowwise`, `gemm_mxfp8`). A Cell implements the harness named after its operator, or
  the one its manifest names with `harness`.
- **Importing a harness is free.** No framework import, no GPU, no compilation at import; the
  functions import what they need when called.
- **A harness is a contract, so it changes rarely and never silently.** Adding a layout or a
  precision is an addition. Changing a tolerance, the inputs or the timing protocol changes what
  every existing record of the operator means: it is a PR of its own, the protocol gets a new name
  (`gemm-latency-v2`), and records of different protocol names are not compared.
- **A bug found in one Cell becomes a case of the harness.** Cells do not share algorithm code,
  so a fix does not travel between them; the case that exposes the bug does. Adding it here makes
  every Cell of the operator meet it in its next validation. This is an addition to the checks,
  not a change of tolerance or protocol.
- **A harness does not select, build or load kernels**, and it knows no Cell. It is given
  callables.
- **Thresholds have a stated reason and a tested margin.** The harness's own tests show that a
  correct kernel passes with room to spare and that each kind of wrong kernel fails
  (`tests/pytorch/core/test_kernel_harness.py`).

## What exists

| Operator | Module | Frameworks | Layouts | Precisions |
|---|---|---|---|---|
| `gemm` | [`gemm.py`](gemm.py) | PyTorch (`fn(a, b, out)` on torch tensors) | NT, NN, TN | bf16, fp16, fp32 |
| `gemm_fp8_tensorwise` | [`gemm_fp8_tensorwise.py`](gemm_fp8_tensorwise.py) | PyTorch (`fn(a, a_scale_inv, b, b_scale_inv, out)`: E4M3 operands with one float32 scale each, bfloat16 output) | NT, NN, TN | fp8_e4m3 |
| `gemm_fp8_rowwise` | [`gemm_fp8_rowwise.py`](gemm_fp8_rowwise.py) | PyTorch (the same, scales float32 `[m]` and `[n]`) | NT, NN, TN | fp8_e4m3 |
| `gemm_mxfp8` | [`gemm_mxfp8.py`](gemm_mxfp8.py) | PyTorch (`fn(a, a_scale, b, b_scale, out)`, E8M0 scales per row and block of 32) | NT | mxfp8_e4m3 |

**Native entries.** `gemm.py` also defines the C signature of a native GEMM entry
(`NATIVE_SIGNATURE`: buffers, `m`, `n`, `k`, a precision index, the stream, an error buffer;
one function per layout) and `bind_native`, which turns such a function into `fn(a, b, out)` for
PyTorch. `primus_turbo.kernels.entry` uses it for Cells with `abi: c`. A harness without
`bind_native` has no native Cells yet. A native entry returns 0, 1 (bad argument), 2 (outside the
contract) or 3 (failure at run time).

**`supports`.** The `request` a GEMM Cell's `supports` receives has `layout`, `precision`, `m`, `n`,
`k` and `contiguous` (both operands).

Not covered yet: JAX and framework-independent callers of the same operator contract, the MX
formats other than MXFP8, FP8 with block-wise scales, accumulation into `out`, and operators other
than GEMM.
