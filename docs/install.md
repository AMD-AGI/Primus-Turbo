# Installation and Development

Every install method, editable installs for development, running the tests and building packages. The
requirements are in the [README](../README.md#quick-start).

> Releases, the Docker images and the prebuilt index carry the operators of `main`. What this branch
> describes is installed [from its source](#install-from-source).

- [1. Installation](#1-installation)
- [2. Development](#2-development)
- [3. Testing](#3-testing)
- [4. Packaging](#4-packaging)

## 1. Installation

### Docker (Recommended)

Use the pre-built AMD ROCm image from [Docker Hub](https://hub.docker.com/r/rocm/primus/tags):

```bash
# PyTorch Ecosystem
docker pull rocm/primus:v26.8

# JAX Ecosystem
docker pull rocm/jax-training:maxtext-v26.8
```

You can also use the official ROCm PyTorch image from [Docker Hub](https://hub.docker.com/r/rocm/pytorch).

### Install from Prebuilt Index

> **Prerequisite:** install inside an environment that already has **ROCm PyTorch** — e.g. the `rocm/primus` image above, or the official [`rocm/pytorch`](https://hub.docker.com/r/rocm/pytorch) image. Primus-Turbo builds against your existing torch and does **not** install torch for you; in a bare environment `pip` would otherwise pull a non-ROCm torch.

```bash
# PyTorch backend (latest)
pip3 install --no-build-isolation "primus-turbo[pytorch]" \
    --extra-index-url https://amd-agi.github.io/Primus-Turbo/simple/

# Pin a specific version
pip3 install --no-build-isolation "primus-turbo[pytorch]==0.8.0" \
    --extra-index-url https://amd-agi.github.io/Primus-Turbo/simple/
```

> The index currently serves **source distributions (sdist)**, so install compiles HIP kernels locally (needs the ROCm toolchain; supports gfx942 / gfx950). Prebuilt wheels are planned. Keep `--no-build-isolation` so the build uses your preinstalled torch.

### Install from Source

```bash
git clone --recursive -b refactor/kernel-cell https://github.com/AMD-AGI/Primus-Turbo.git
cd Primus-Turbo

# Install build/runtime dependencies first
pip3 install -r requirements.txt

# Default backend: PyTorch
pip3 install --no-build-isolation ".[pytorch]"

# JAX backend
PRIMUS_TURBO_FRAMEWORK="JAX" pip3 install --no-build-isolation ".[jax]"
```

### Install from GitHub URL (without cloning)

```bash
# Install from default branch
pip3 install --no-build-isolation "git+https://github.com/AMD-AGI/Primus-Turbo.git"

# Install from a specific branch
pip3 install --no-build-isolation "git+https://github.com/AMD-AGI/Primus-Turbo.git@refactor/kernel-cell"
```

> Note:
> - `".[pytorch]"` / `".[jax]"` means install from current local repo with extras.
> - Extras select Python dependencies. Source compilation target is controlled by `PRIMUS_TURBO_FRAMEWORK`.

## 2. Development

For contributors, use editable mode (`-e`) so that code changes take effect immediately without reinstalling.

```bash
git clone --recursive https://github.com/AMD-AGI/Primus-Turbo.git
cd Primus-Turbo

pip3 install -r requirements.txt
pip3 install --no-build-isolation -e ".[pytorch]" -v

# (Optional) Set GPU_ARCHS environment variable to specify target AMD GPU architectures.
GPU_ARCHS="gfx942;gfx950" pip3 install --no-build-isolation -e ".[pytorch]" -v

# (Optional) Set PRIMUS_TURBO_FRAMEWORK to compile for a specific framework.
# Supported values: PYTORCH (default), JAX.
# For example, to compile for JAX:
PRIMUS_TURBO_FRAMEWORK="JAX" pip3 install --no-build-isolation -e ".[jax]" -v

# (Optional) ccache/sccache are auto-detected on PATH to speed up incremental rebuilds.
# Just install ccache or sccache and the build will use it automatically.
```

See [Environment variables](./env.md) for every build-time and runtime variable Primus-Turbo reads.

## 3. Testing

```bash
python -m primus_turbo.kernels check                      # the Kernel Cell contracts: no GPU, no build
pytest tests/pytorch/ -n 8                                # the public operators, PyTorch
pytest tests/pytorch/ -n 8 --deterministic-only           # their deterministic mode
pytest tests/jax/ -n 8                                    # JAX
python -m primus_turbo.kernels test [<kernel id> ...]     # the Cells' own tests (those of another GPU skip)
```

`tests/` needs the checkout built in place (`pip install --no-build-isolation -e .`). Which test
covers what: [Architecture § Tests](./architecture.md#tests).

## 4. Packaging

`pip` installation behavior:
1. Use a compatible wheel (`.whl`) if available.
2. Fall back to source distribution (`sdist`, `.tar.gz`) when no wheel matches.

Artifact roles:
- **wheel**: prebuilt binary package, fast install, no local C++/HIP build.
- **sdist**: source package, slower install, requires local toolchain, fallback path.

### Build artifacts
```bash
# Build wheel (binary distribution)
python3 -m build --wheel --no-isolation

# Build sdist (source distribution)
python3 -m build --sdist --no-isolation
```

### Verify wheel install
```bash
pip3 install --no-build-isolation ./dist/primus_turbo-XXX.whl
```

### Verify source fallback install
```bash
pip3 install --no-build-isolation ./dist/primus_turbo-XXX.tar.gz
```

> Tip:
> Run import checks outside the source tree (for example under `/tmp`) to avoid importing local source files by accident.
