# Contributing to Primus-Turbo

Welcome! We appreciate your interest in contributing to **Primus-Turbo**. This document outlines guidelines and best practices to help you contribute effectively.


## Table of Contents
- [Contributing to Primus-Turbo](#contributing-to-primus-turbo)
  - [Table of Contents](#table-of-contents)
  - [📋 Before You Start](#-before-you-start)
  - [📂 Project Structure](#-project-structure)
  - [🧩 Where a Change Goes](#-where-a-change-goes)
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

- Make sure you have a working ROCm environment (see [docs/install.md](docs/install.md)); gfx942, gfx950 and gfx1250 are supported.


## 📂 Project Structure
```
Primus-Turbo/
├── primus_turbo/          # Python package
│   ├── pytorch/           # the PyTorch front end; bindings/ (C++)
│   │   ├── ops/<operator>/    # one folder per operator: public API and autograd, contracts/, dispatch/
│   │   └── core/dispatch/     # what the operators share of the choice of a kernel
│   ├── jax/               # JAX front end, bindings/ (C++)
│   ├── kernels/           # Kernel Cells, <operator>/<arch>/<cell>/, and the tools that read them;
│   │                      #   <operator>/_common/: components that implement that operator
│   ├── common/            # components of no one operator that several Cells are built from; package utilities
│   └── capabilities.py    # what an installed Primus-Turbo has, for other repositories to ask
├── tools/, setup.py       # build: compiles what the manifests of Cells and components list
├── tests/                 # public operators and tooling (a Cell's tests are in the Cell)
├── benchmark/             # model shapes through the public operators
├── docs/                  # usage, architecture, install
└── agent/                 # skills for coding agents
```

How a call reaches a kernel, and what each directory is for: [docs/architecture.md](docs/architecture.md).


## 🧩 Where a Change Goes

| Change | Where | Read first |
|---|---|---|
| a new kernel, or a faster one for some shapes | a new Kernel Cell, `primus_turbo/kernels/<operator>/<arch>/<cell>/` | [Kernel Cell rules](primus_turbo/kernels/README.md), [kernel-develop](agent/skills/kernel-develop/SKILL.md) |
| a fix or tuning of an existing kernel | that Cell's directory only | the same |
| code several kernels are built from | a component, in a PR of its own: `primus_turbo/kernels/<operator>/_common/` when it implements that operator, `primus_turbo/common/` when it is of no operator | [components](primus_turbo/common/README.md) |
| which kernel an operator runs: default, limits, fallback | `primus_turbo/pytorch/ops/<operator>/dispatch/` | [develop-feature](agent/skills/primus-turbo-develop/develop-feature/SKILL.md) |
| an operator's arguments or autograd | `primus_turbo/pytorch/ops` | the same |
| what correct means or how time is measured | `primus_turbo/pytorch/ops/<operator>/contracts/`, in a PR of its own | [Kernel Cell rules](primus_turbo/kernels/README.md) |

One kind of change per PR, and one Cell per PR. For a new Cell, use an existing Cell with the
same contract as a reference. Nothing outside the new directory needs to change.

```bash
python -m primus_turbo.kernels list --operator <operator>
python -m primus_turbo.kernels check
python -m primus_turbo.kernels test  <kernel id>
python -m primus_turbo.kernels bench <kernel id> --record
```

### Names

* **A Cell** is named `<precision>_<layout>_<specialization>_<backend>[_<variant>]`, each part only
  where it helps (`bf16_persistent_triton`, `mxfp8_nt_grouped_m_tdm_flydsl`). Its path is its kernel
  ID and is never renamed or reused.
* **The architecture is a directory**, the gfx ID (`gfx942`, `gfx950`, `gfx1250`), or `generic` for a
  Cell whose source fits several. Product names (`MI455X`) are not used in paths. In a component, a
  compile unit for one architecture is in such a directory or ends in `_<gfx ID>`; `kernels check`
  reports any other spelling, which the build would compile for every architecture.
* **Dispatch files** are `primus_turbo/pytorch/ops/<operator>/dispatch/api.py` and `_<family>.py`, where `<family>` is
  the dtype family the dispatcher handles (`fp8` covers tensorwise, rowwise, blockwise and MX-blockwise),
  with the defaults in `policies/<arch>.py`. They import no front end.
* **Tuning tables and the rule that picks a row** are `src/config.py` of the Cell.
* **Names looked up at run time** (FlyDSL kernel names, `torch.library` op names, environment
  variables) keep the architecture in the name.
* **Tests on gfx1250.** A test under `tests/` runs on gfx1250 only when it opts in: it is in a
  `gfx1250/` directory or carries `pytest.mark.gfx1250`. A Cell's own tests skip themselves on
  another architecture.
* **Other repositories ask through `primus_turbo.capabilities`**, never by probing directories. A
  feature is stated there as the contracts it needs (operator, contract, precision, layout, and an
  entry that accumulates where it must), and answered from the manifests of the Cells. No list of
  the kernels of an architecture is kept: a new or replaced Cell of the same contract edits nothing
  outside its directory. Only a new *feature* is added to `capabilities.py`.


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

On a pull request, CI runs the PyTorch test files that use what the PR changes: the functions, classes and variables that
differ from the base branch, directly or through other code (`tools/ci/select_tests.py`; the log of the `unittest-scope`
job says why each file was selected). It runs all of them when the PR changes the build, how CI runs the tests, a hook or
autouse fixture in `tests/conftest.py`, or a file of the package that is not Python (C++ and manifests). A push to `main` runs
every unit test, and so does a manual run of the workflow on a branch. The selection reads imports and names in the source,
so a test should import what it covers, and code should spell out the names it looks up at run time.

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

- `gemm`, `grouped-gemm`, `fp8`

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
fix(grouped-gemm): keep rows of empty groups untouched
```
Bad Example:
```
update gemm
fix bug
```
