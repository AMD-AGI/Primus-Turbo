# Building Zero

## External dependencies

| Dependency | Used for |
| --- | --- |
| PyTorch, ROCm build | headers and libraries of the extension (`c10`, `torch`, `torch_cpu`, `torch_python`, `c10_hip`, `torch_hip`), `BuildExtension` (ninja), `ROCM_HOME` |
| ROCm: `hipcc`, HIP runtime (`amdhip64`) | compiling and running the HIP sources |
| ROCm: static `libhsakmt.a`, and `libdrm`, `libdrm_amdgpu`, `libnuma` (`<rocm>/lib/rocm_sysdeps/lib` in the ROCm SDK wheels) | creating the user-mode SDMA queues through the KFD thunk |
| `ninja`, `setuptools` (`pyproject.toml` pins 69.5.1 for isolated builds) | the build |
| `rocminfo` | only for `GPU_ARCHS` unset or `native` |

Vendored: `third_party/hipkittens` (headers). Nothing from Primus-Turbo is needed to build, install,
import or test Zero; Primus-Turbo only adds the integration cases (FlyDSL backend, DeepEP comparison,
`ZeroEPTokenDispatcher`).

## Build configuration

`build_config.py` is the only description of the extension; `setup.py` here and Primus-Turbo's
`setup.py` both load it:

- `target_arch(GPU_ARCHS)`: gfx1250 if listed, else gfx950, else none (`native` or unset: the GPU
  `rocminfo` reports first).
- `sources(arch)`: every `.cpp` / `.cu` under `csrc`, without the other architecture's `<arch>/`
  directories. The sources compile as written (no hipify).
- `compile_args(arch)`: `-O3`, C++20, hidden visibility (host), the HIP options of the kernels
  (half / bfloat16 operators on, `-fno-offload-uniform-block`, the three `-mllvm` options,
  `-amdgpu-coerce-illegal-types=1` where hipcc accepts it), `-DPRIMUS_TURBO_<ARCH>
  --offload-arch=<arch>` for host and device alike, `-parallel-jobs=$MAX_JOBS` (default 64). No
  `-fgpu-rdc`: every object carries its finished device code and the link generates none.
- `link_args()`: `libhsakmt.a` with its symbols hidden (`--exclude-libs`; ROCr carries its own copy),
  `libdrm`, `libdrm_amdgpu`, `libnuma`, an rpath to `rocm_sysdeps/lib`.
- `build_extension_class()`: PyTorch's `BuildExtension` with header dependencies for the HIP sources:
  PyTorch's ninja rule for them has none on ROCm, so the rule here writes the host compilation's
  (`-MMD`) and appends those of a device-only preprocess per architecture (headers reached only in
  device code). An edit to any header recompiles exactly the objects that include it.

`MAX_JOBS` is part of every compile command (`-parallel-jobs`): keep it the same between builds, or
every file recompiles.

## Build and install

```bash
GPU_ARCHS=gfx1250 zero/build.sh                 # in place: python/primus_zero/_C*.so; from any directory
cd zero && pip install -e . --no-build-isolation # editable install (builds the extension)
cd zero && pip install . --no-build-isolation    # regular install
```

`zero/build.sh` and `cd zero && ./build.sh` are the same build (same commands; a second run recompiles
nothing). Objects go to `zero/build/`.

## Clean and incremental builds

Measured on the gfx1250 container (256 cores, HIP 7.18 from the ROCm SDK wheels, PyTorch 2.14), no ccache, `MAX_JOBS=64`,
the standalone build (`python setup.py build_ext`, out of tree):

| Change | Objects recompiled | Time |
| --- | --- | --- |
| clean | all 10 | 19.8 s (gfx950: 19.6 s) |
| none | 0 (the link still runs) | 1.4 s |
| `ep/zero_ep.cu` | `ep/zero_ep.o` | 5.0 s |
| `ep/gfx1250/post.cuh` (device-only header) | `ep/zero_ep.o` | 5.0 s |
| `gemm/gfx1250/mainloop.cuh` | `gemm/gfx1250/zero_gemm.o`, `collective_gemm/gfx1250/zero_collective_gemm.o` | 3.9 s |
| `collective_gemm/schedule.cuh` | `collective_gemm/gfx1250/zero_collective_gemm.o` | 3.9 s |
| `runtime/sdma/sdma_queue.cuh` | `collective/zero_collective.o`, `ep/zero_ep.o` | 5.1 s |
| `runtime/sync/sys_sync.cuh` | the 5 kernel objects | 5.0 s |
| `pytorch/zero_ep.cpp` | `pytorch/zero_ep.o` | 8.5 s |

Inside Primus-Turbo's build (below), an edit under
`zero/` recompiles only Zero's objects and relinks only `primus_zero._C` (6.8 s for `ep/zero_ep.cu`);
a build with nothing changed takes 3.0 s and recompiles nothing.

## Primus-Turbo integration

Primus-Turbo's `setup.py` loads `zero/build_config.py` and adds `config.extension(arch)` to its
extensions, so both builds compile the same sources with the same flags (Turbo's build driver adds
its ccache launcher); the extension built either way has the same code objects. It links neither
`libprimus_turbo_kernels` nor `primus_turbo.pytorch._C`, so an edit under `zero/` never relinks
those.

- When: a PyTorch build (`PRIMUS_TURBO_FRAMEWORK` includes `PYTORCH`) whose `GPU_ARCHS` includes
  gfx1250 or gfx950; the extension is built for gfx1250 if both are listed.
- Otherwise (gfx942 only, JAX only), or without `libhsakmt.a` (a warning), Primus-Turbo builds without
  it; `primus_zero` is still installed and `primus_zero.runtime.available()` is False.
- The package: Primus-Turbo installs `primus_zero` (`package_dir` `zero/python/primus_zero`) and keeps
  `primus_turbo.zero` as re-exports of it. The sdist carries `zero/` (`MANIFEST.in`).
- Installing Primus-Turbo and a separate `primus-zero` in one environment makes two installs of
  `primus_zero`; use one or the other.

## Detached-directory validation

Zero builds and runs from a copy of `zero/` alone:

```bash
cp -r zero /tmp/zero-standalone && cd /tmp/zero-standalone
GPU_ARCHS=gfx1250 ./build.sh
python -m pip install -e . --no-build-isolation
python -c "import primus_zero, primus_zero._C; print(primus_zero.__file__)"
HSA_ENABLE_SDMA=0 python -m pytest tests/
```

with Primus-Turbo not installed. The results of the refactor's run (load paths, `ldd`, imports,
tests) are in [refactor/report.md](refactor/report.md).

## Known limitations

- One architecture per build; gfx942 and other targets are not supported.
- The link runs on every build (PyTorch's `BuildExtension` forces the build step so that ninja
  decides what to recompile); about 1 s.
- `primus_zero._C` has no runpath to PyTorch's libraries (`libc10`, `libtorch*`); they come from the
  loaded `torch`, which `import primus_zero` imports first.
