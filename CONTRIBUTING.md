# Contributing to Primus-Turbo

Welcome! We appreciate your interest in contributing to **Primus-Turbo**. This document outlines guidelines and best practices to help you contribute effectively.


## Table of Contents
- [Contributing to Primus-Turbo](#contributing-to-primus-turbo)
  - [Table of Contents](#table-of-contents)
  - [📋 Before You Start](#-before-you-start)
  - [📂 Project Structure](#-project-structure)
  - [🧩 Kernel File Naming Convention](#-kernel-file-naming-convention)
  - [🎨 Code Style \& Linting](#-code-style--linting)
  - [🌿 Branch Naming Convention](#-branch-naming-convention)
    - [Type](#type)
    - [Scope (optional)](#scope-optional)
  - [📝 Commit Message Convention](#-commit-message-convention)



## 📋 Before You Start

Before contributing, please:

- Read our README.md to understand the project's goals and architecture.

- Check existing issues and discussions.

- If your contribution is significant (new op, backend integration, design refactor), please open an issue first to discuss your approach.

- Make sure you have a working ROCm environment (ROCm ≥ 6.3 recommended, GFX942/GFX950 tested).


## 📂 Project Structure
```
Primus-Turbo/
├── csrc/                  # Core C++/CUDA/HIP sources
│   ├── include/           # Public headers for kernels & common utilities
│   ├── kernels/           # Core CUDA/HIP kernel implementations
│   ├── pytorch/           # PyTorch C++ bindings for custom operators
│   └── jax/               # JAX C++ bindings (XLA FFI handlers)
├── primus_turbo/          # Python package
│   ├── pytorch/           # PyTorch Python frontend
│   ├── jax/               # JAX Python frontend
│   ├── triton/            # Triton kernel implementations
│   ├── kernels/           # Kernel Cells: independent kernels, <operator>/<arch>/<cell>/
│   └── common/            # Shared utilities and kernel components
├── tests/                 # Unit & Integration Tests
└── benchmark/             # Performance benchmarks
```


## 🧩 Kernel File Naming Convention

> New independent kernels can be added as **Kernel Cells** under
> `primus_turbo/kernels/<operator>/<arch>/<cell>/`, each with its own manifest, tests and benchmark
> ([contract](primus_turbo/kernels/README.md), [migration guide](docs/design/kernel_cells.md)).
> Cells share primitives and knowledge, not kernel implementations: each Cell keeps its own
> algorithm, duplicated code between Cells is acceptable, and only stable low-level primitives go
> into `primus_turbo/common/`.
> The conventions below apply to the existing backend-centric trees, which are unchanged.

Kernel files follow a uniform **`<op>_<dtype>_<role>.py`** pattern so new kernels
slot in predictably. Read the name left-to-right: **operation → data type → role**.

| Segment   | Values | Notes |
|-----------|--------|-------|
| `<op>`    | `gemm`, `grouped_gemm`, `attention`, `rmsnorm`, `swiglu`, ... | The mathematical operation. **Always first**; matches the containing directory. |
| `<dtype>` | see below | **Optional** — omit for dtype-agnostic files (e.g. `grouped_gemm_utils.py`). |
| `<role>`  | `impl`, `kernel`, `utils`, `heuristic` | What the file *is*. **Always last**. |

### Two layers, two `<dtype>` vocabularies (intentional)

The frontend and the FlyDSL kernel layer use `<dtype>` at **different abstraction
levels** — do not "unify" them, the difference carries meaning:

* **PyTorch frontend** — `primus_turbo/pytorch/kernels/<op>/<op>_<family>_impl.py`.
  Here `<dtype>` names the **dtype *family* the dispatcher handles**, not one
  concrete format:
  * `fp8` → the fp8 family (tensorwise / rowwise / blockwise / **mx**-blockwise)
  * `fp4` → the fp4 family (currently mx; routed across hipBLASLt / AITER backends)
  * `fp6` → the fp6 family (currently mx, E2M3; FlyDSL-hybrid, FlyDSL and AITER backends)
  * So `gemm_fp8_impl.py` legitimately dispatches into **both** the plain-fp8 and
    the mxfp8 kernels — do **not** rename it to `mxfp8`.

* **FlyDSL kernel layer** — `primus_turbo/flydsl/<op>/<op>_<format>_kernel.py`.
  Here `<dtype>` names **one concrete on-wire format**, because each file is a
  single format-specific kernel: `bf16`, `fp16`, `fp8` (tensorwise), `mxfp8`, `mxfp6`, `mxfp4`.

### `<role>` vocabulary

* `impl`      — PyTorch frontend op implementation / backend dispatch
* `kernel`    — a FlyDSL / Triton compute kernel
* `utils`     — shared helpers for one op
* `heuristic` — parameter-selection logic for a kernel

### Examples

```
primus_turbo/pytorch/kernels/gemm/gemm_fp8_impl.py               # frontend, fp8 family
primus_turbo/pytorch/kernels/grouped_gemm/grouped_gemm_utils.py  # dtype-agnostic helpers
primus_turbo/flydsl/gemm/gemm_mxfp8_kernel.py                    # concrete mxfp8 kernel
primus_turbo/flydsl/grouped_gemm/grouped_gemm_fp8_kernel.py      # concrete fp8 grouped kernel
```

When adding a kernel: take `<op>` from the directory name, pick the **narrowest
correct** `<dtype>` for that layer, and end with the matching `<role>`.

### Architecture-specific kernels

A FlyDSL kernel written for one GPU architecture says so with a **directory**, not in its
file name: it goes in `primus_turbo/flydsl/<op>/<arch>/`, where `<arch>` is the gfx ID
(`gfx950`, `gfx1250`). Product names (`MI455X`) and other aliases (`w32`) are not used in
paths.

| Layer | Where the architecture goes | Example |
|-------|-----------------------------|---------|
| FlyDSL kernels | `flydsl/<op>/<arch>/`, files named as above without the architecture | `flydsl/gemm/gfx1250/gemm_mxfp8_kernel.py` |
| ... several kernel families of one op | one more level, `flydsl/<op>/<arch>/<variant>/` | `flydsl/attention/gfx1250/mha/`, `flydsl/attention/gfx1250/mla/` |
| PyTorch frontend | a tag in the file name, `<op>_<backend>_<arch>[_<variant>]_impl.py` | `attention_flydsl_gfx1250_mla_impl.py` |
| C++ / HIP sources | a tag in the file name, `<name>_<arch>.cu`, or an `<arch>/` directory. The build selects the extension's sources by the file-name tag alone, so a `.cu` keeps it inside an `<arch>/` directory too | `hk_attn_fwd_d128_gfx950.cu`, `hipkittens/gfx1250/mla/` |
| Tests | `tests/pytorch/ops/<arch>/`, files named without the architecture | `tests/pytorch/ops/gfx1250/test_gemm_mxfp8.py` |

* **Mirror the counterpart.** A file in an architecture directory carries the name the
  same kernel has, or would have, without an architecture (`gemm/gemm_mxfp8_kernel.py` and
  `gemm/gfx1250/gemm_mxfp8_kernel.py`), so the two can be read side by side.
* **Register it in the architecture's manifest.** `primus_turbo/arch/<arch>.py` lists the
  kernel packages, the implementation modules and the features built on them. It is the
  place that says where an architecture's code is, and what
  `primus_turbo.capabilities` answers from. `tools/check_arch_layout.py` (pre-commit)
  fails when a tagged path under `primus_turbo/` or `csrc/` is not listed, when something
  listed does not exist, when the tag is not a whole name segment, when a directory name
  carries the tag next to other text (`gfx1250_mla/` instead of `gfx1250/mla/`), or when a
  file name under `primus_turbo/flydsl/` carries it instead of sitting in an `<arch>/`
  directory. The check sees tagged paths only: tag what is specific to an architecture, or
  list it by hand (as the FlyDSL DeepEP is). An architecture gets a manifest when someone
  needs one; gfx1250 has one. gfx950 and gfx942 have none, so their kernels, tagged or
  not, are not checked.
* **Older names.** Kernels from before the directory rule still carry the tag in a file or
  directory name (`grouped_gemm_bf16_kernel_gfx1250.py`, `attention/gfx950_mla/`). Those of
  an architecture with a manifest are its `LEGACY_TAGGED` list, one entry per name, which
  only gets shorter: an entry goes when its code moves into an `<arch>/` directory, and
  nothing is added.
* **Keep a launcher and the helpers it calls in one directory.** FlyDSL folds the source
  of a plain Python helper into a kernel's disk-cache key only when the helper is in the
  launcher's directory. A helper that has to be shared across directories must be made
  part of the key by the package that uses it (hash its source into a module-level
  constant the launchers read, as `flydsl/attention/gfx1250/mla/__init__.py` does);
  otherwise an edit to it keeps serving kernels compiled before the edit.
* **Tuning tables and selection logic** belong in a `*_heuristic.py` next to the kernel
  (`gemm/gfx1250/gemm_mxfp8_heuristic.py`; most existing tables are still inside the
  kernel files).
* **Names that are looked up at run time do not follow the directory rule.** FlyDSL
  kernel names, `torch.library` op names (`primus_turbo::flash_attn_flydsl_gfx1250_forward`),
  entry points (`gemm_mxfp8_gfx1250`) and environment variables keep the architecture in
  the name.
* **Tests on gfx1250.** Tests are skipped on gfx1250 unless they opt in: a test under a
  `gfx1250/` directory, or in a file whose name carries the `gfx1250` tag, runs there, and
  a test (or a whole file) elsewhere opts in with `pytest.mark.gfx1250`. New test files go
  in `tests/pytorch/ops/gfx1250/`; `tests/conftest.py` needs no edit.
* **Tell other repositories through `primus_turbo.capabilities`.** Code outside
  Primus-Turbo must not probe directories or import internal modules to find out whether
  a feature is there; add the feature to the manifest's `FEATURES`.


## 🎨 Code Style & Linting

We use [**Ruff**](https://docs.astral.sh/ruff/) for Python linting and formatting (it replaces black / isort / autoflake), and `clang-format` for C++/HIP code. All checks run through [pre-commit](https://pre-commit.com/) and are enforced in CI.

Set up once after cloning:
```bash
pip install -r requirements.txt
pre-commit install
```
After this, the hooks run automatically on every `git commit`. To check all files manually (e.g. before opening a PR):
```bash
pre-commit run --all-files
```
You can also run Ruff directly without pre-commit:
```bash
ruff check --fix .   # lint + auto-fix (import sorting, unused imports, ...)
ruff format .        # format code
```
Ruff rules live in `pyproject.toml`; tool versions are pinned in `.pre-commit-config.yaml` and `requirements.txt`.


## 🧪 Unit Tests in CI

On a pull request, CI runs the PyTorch and JAX test files that use what the PR changes: the functions, classes and variables
that differ from the base branch, and the C++ operators that depend on changed C++ code, directly or through other code
(`tools/ci/select_tests.py`; the log of the `unittest-scope` job says why each file was selected). When no JAX test uses the
change, the JAX jobs are skipped, their build included. CI runs all tests when the PR changes how everything is built, how
CI runs the tests, or a hook or autouse fixture in `tests/conftest.py`. A push to `main` runs every unit test, and so does a
manual run of the workflow on a branch. The selection reads imports and names in the source, so a test should import what it
covers, and code should spell out the names it looks up at run time. A JAX test file named `*_gfx950.py` or `*_flydsl.py`
must skip all its tests on other GPUs: CI may leave out the gfx942 job for it.

When tests fail, CI retries only those (`tools/ci/run_pytest.py`) and names them in a warning on the run. A test that passes
on the retry may be flaky, or depend on the tests that ran before it.


## 🌿 Branch Naming Convention
Please follow this branch naming convention for all feature and bug fix branches:
```
<type>/<scope>/<short-description>
```

### Type
| Type       | Purpose                                     |
| ---------- | ------------------------------------------- |
| `feat`     | New feature or functionality                |
| `opt`      | Performance optimization or tuning          |
| `fix`      | Bug fix                                     |
| `docs`     | Documentation update                        |
| `refactor` | Code refactoring (no functionality change)  |
| `test`     | Tests and test-related changes              |
| `chore`    | Miscellaneous changes (e.g., build scripts) |
| `ci`       | Continuous integration-related changes      |


### Scope (optional)
The scope typically refers to a module, operator, backend, or feature area. Examples:

- `gemm`, `fp8`, `rmsnorm`

- `pytorch`, `jax`, `triton`, `kernels`

- `build`, `docsite`, `bench`

Use your judgment to choose an appropriate scope that improves readability.


## 📝 Commit Message Convention
We follow [Conventional Commits](https://www.conventionalcommits.org/) for commit messages.
```
<type>(<scope>): <short description>
```
Good Example:
```
feat(gemm): add fp16/bf16 gemm kernel
opt(fp8): improve quantization performance
fix(attention): correct masking in causal attention
```
Bad Example:
```
update gemm
fix bug
```
