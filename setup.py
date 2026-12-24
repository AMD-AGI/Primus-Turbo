###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import os
import platform
import re
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

from setuptools import find_packages, setup

PROJECT_ROOT = Path(os.path.dirname(__file__)).resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.build_ext import TurboBuildExt, _join_rocm_home
from tools.build_utils import (
    HIPExtension,
    build_ck_backend,
    get_gpu_arch,
    is_package_installed,
    keep_timestamps_of_unchanged_hipify_outputs,
)

# -------- Framework Switches ---------
# PRIMUS_TURBO_FRAMEWORK="PYTORCH;JAX"


def _load_cell_metadata():
    """primus_turbo/kernels/_cell.py as a module of its own: it reads manifest.yaml and component.yaml
    (PyYAML) and imports nothing of the package, which is not built yet."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_primus_turbo_cell_metadata", PROJECT_ROOT / "primus_turbo" / "kernels" / "_cell.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CELL_METADATA = _load_cell_metadata()

PRIMUS_TURBO_FRAMEWORK = [
    fw.strip().upper() for fw in os.environ.get("PRIMUS_TURBO_FRAMEWORK", "PYTORCH").split(";")
]
BUILD_TORCH = "PYTORCH" in PRIMUS_TURBO_FRAMEWORK
BUILD_JAX = "JAX" in PRIMUS_TURBO_FRAMEWORK

# -------- Supported GPU ARCHS --------
SUPPORTED_GPU_ARCHS = ["gfx942", "gfx950", "gfx1250"]

# -------- Optional CK GEMM backend --------
# The CK (ck_tile) GEMM kernels are an optional backend controlled via the
# PRIMUS_TURBO_BUILD_CK env var (enabled by default). When enabled it defines the
# -DBUILD_CK_BACKEND guard macro for the host bindings and includes its kernel sources;
# when disabled the sources are excluded and the host bindings fall back to stubs.
# CK is additionally force-disabled on gfx1250 (unsupported), regardless of the env var.
#
# A component that needs CK says so in its component.yaml (option: ck).
#
# A Cell under kernels/<operator>/<arch>/ is built when <arch> is one of the build's architectures,
# and a binding guards what it calls of such a Cell with the PRIMUS_TURBO_<ARCH> macro.


def get_submodule_folders():
    """Parse .gitmodules and return list of submodule paths."""
    gitmodules_path = os.path.join(PROJECT_ROOT, ".gitmodules")
    if not os.path.exists(gitmodules_path):
        return []
    with open(gitmodules_path) as f:
        return [
            os.path.join(PROJECT_ROOT, line.split("=")[1].strip())
            for line in f
            if line.strip().startswith("path")
        ]


def check_submodules():
    """Check and initialize git submodules if needed."""
    submodule_folders = get_submodule_folders()
    if not submodule_folders:
        return

    for folder in submodule_folders:
        if not os.path.isdir(folder) or not os.listdir(folder):
            try:
                print("[Primus-Turbo] Initializing git submodules...")
                subprocess.run(
                    ["git", "submodule", "sync", "--recursive"],
                    cwd=PROJECT_ROOT,
                    check=True,
                )
                subprocess.run(
                    ["git", "submodule", "update", "--init", "--recursive"],
                    cwd=PROJECT_ROOT,
                    check=True,
                )
            except Exception as e:
                print(f"[Primus-Turbo] Failed to initialize submodules: {e}")
                print(
                    "[Primus-Turbo] Please run: git submodule sync && git submodule update --init --recursive"
                )
                sys.exit(1)
            return
    print("[Primus-Turbo] Submodules already initialized.")


# -------- Kernel Cells (primus_turbo/kernels) --------
def kernel_cell_package_data():
    """The files of the Cells, the components and the harnesses that are not Python modules of a
    package (a Cell's directories have no __init__.py, so find_packages does not see them), relative
    to primus_turbo/. Listed file by file: what hipify writes beside a source (x_hip.h, x.hip) and
    the caches of a run are not part of a Cell. tests/pytorch/core/test_kernel_cell.py holds this to
    the files on disk."""
    package = PROJECT_ROOT / "primus_turbo"
    skipped = ("__pycache__", "_built")
    files = [package / "kernels" / "README.md", package / "common" / "README.md"]
    files += sorted((package / "kernels").glob("*/README.md"))
    files += sorted((package / "kernels").glob("*/_harness/*.py"))
    for cell in sorted((package / "kernels").glob("*/*/*/manifest.yaml")):
        files += sorted(p for p in cell.parent.rglob("*") if p.is_file())
    for component in sorted((package / "common").rglob("component.yaml")):
        files += sorted(p for p in component.parent.rglob("*") if p.is_file() and p.suffix != ".py")
    return [
        f.relative_to(package).as_posix()
        for f in files
        if f.is_file()
        and not any(part in skipped for part in f.parts)
        and f.suffix not in (".pyc", ".so")
        and not CELL_METADATA._generated_by_hipify(f)
    ]


def build_kernel_cells(offload_arch_list):
    """With PRIMUS_TURBO_BUILD_KERNEL_CELLS=1, compile the native Kernel Cells of the build's
    architectures into <cell>/_built, to ship them; the package_data patterns of what was built.

    Off by default: a native Cell otherwise compiles on first use, into the user's cache. A Cell
    that does not build is reported and left out; it never fails the install.
    """
    if os.environ.get("PRIMUS_TURBO_BUILD_KERNEL_CELLS", "0").strip().lower() not in ("1", "true", "on"):
        return []
    try:
        from primus_turbo.kernels import _build, _cell

        archs = {flag.split("=", 1)[1] for flag in offload_arch_list if flag.startswith("--offload-arch=")}
        cells = [c for c in _cell.discover()[0] if _build.steps(c) and set(c.archs) <= archs]
    except Exception as e:  # noqa: BLE001 -- optional: never fail the install
        print(f"[Primus-Turbo Setup] WARNING: Kernel Cells not built: {type(e).__name__}: {e}")
        return []
    built = 0
    for cell in cells:
        try:
            out = _build.build(cell, into=cell.path / _build.PREBUILT)
            print(f"[Primus-Turbo Setup] Kernel Cell {cell.kernel_id}: {out}")
            built += 1
        except Exception as e:  # noqa: BLE001 -- optional: never fail the install
            print(
                f"[Primus-Turbo Setup] WARNING: Kernel Cell {cell.kernel_id} not built: {type(e).__name__}: {e}"
            )
    return ["kernels/*/*/*/_built/*/*"] if built else []


def native_include_dirs():
    """What every native source of the package is compiled with: the repository root (a binding
    names a Cell's header by its path, primus_turbo/kernels/<operator>/<arch>/<cell>/src/x.h) and
    the components that hold headers, which are included by file name."""
    return [PROJECT_ROOT, *CELL_METADATA.native_include_dirs(PROJECT_ROOT / "primus_turbo")]


def kernel_library_sources():
    """The compile units of libprimus_turbo_kernels: what the components (component.yaml) and the
    Cells (manifest.yaml) declare as ``sources``, for the architectures and the options of this
    build. There is no list here: a Cell or a component joins the build by its own manifest."""
    enabled = {"ck": ck_backend_enabled()}
    units = [
        file
        for file, _owner, option in CELL_METADATA.native_units(PROJECT_ROOT / "primus_turbo")
        if option is None or enabled[option]
    ]
    if len(set(units)) != len(units):
        raise RuntimeError("a compile unit is declared twice: run `python -m primus_turbo.kernels check`")
    return filter_files_by_arch(units)


def get_extras_require():
    extras = {
        "pytorch": [
            "torch",
        ],
        "jax": [
            "jax",
            "jaxlib",
            "pybind11>=3.0.1",
        ],
    }
    return extras


def all_files_in_dir(path, name_extensions=None):
    all_files = []
    for dirname, _, names in os.walk(path):
        for name in names:
            suffix = Path(name).suffix.lstrip(".")
            if name_extensions and suffix not in name_extensions:
                continue
            all_files.append(Path(dirname, name))
    return filter_files_by_arch(all_files)


def filter_files_by_arch(files):
    offload_arch_list, _ = get_offload_archs()
    enabled_gfx942 = "--offload-arch=gfx942" in offload_arch_list
    enabled_gfx950 = "--offload-arch=gfx950" in offload_arch_list
    enable_gfx1250 = "--offload-arch=gfx1250" in offload_arch_list

    filtered_files = []
    for file in files:
        # Normalize to forward slashes so markers match regardless of platform.
        file_str = str(file).replace(os.sep, "/")
        # A source under an <arch>/ directory builds when the arch is in the build.
        arch_dirs = [d for d in file_str.split("/")[:-1] if d in SUPPORTED_GPU_ARCHS]
        if arch_dirs and f"--offload-arch={arch_dirs[-1]}" not in offload_arch_list:
            continue
        if file_str.endswith("_gfx942.cu") or file_str.endswith("_gfx942.hip"):
            if enabled_gfx942:
                filtered_files.append(file)
        elif file_str.endswith("_gfx950.cu") or file_str.endswith("_gfx950.hip"):
            if enabled_gfx950:
                filtered_files.append(file)
        elif file_str.endswith("_gfx1250.cu") or file_str.endswith("_gfx1250.hip"):
            if enable_gfx1250:
                filtered_files.append(file)
        else:
            filtered_files.append(file)
    return filtered_files


def setup_cxx_env():
    DEFAULT_HIPCC = _join_rocm_home("bin", "hipcc")
    user_cxx = os.environ.get("CXX")
    if user_cxx:
        print(f"[Primus-Turbo Setup] Using user-provided CXX: {user_cxx}")
    else:
        os.environ["CXX"] = DEFAULT_HIPCC
        print(f"[Primus-Turbo Setup] No CXX provided. Defaulting to: {DEFAULT_HIPCC}")

    os.environ.setdefault("CMAKE_CXX_COMPILER", os.environ["CXX"])
    os.environ.setdefault("CMAKE_HIP_COMPILER", os.environ["CXX"])
    print(f"[Primus-Turbo Setup] CMAKE_CXX_COMPILER set to: {os.environ['CMAKE_CXX_COMPILER']}")
    print(f"[Primus-Turbo Setup] CMAKE_HIP_COMPILER set to: {os.environ['CMAKE_HIP_COMPILER']}")


def get_commit():
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=PROJECT_ROOT,
            )
            .decode("ascii")
            .strip()
        )
    except Exception:
        return "unknown"


def write_build_info():
    """Codegen primus_turbo/_build_info.py: git/build metadata + enabled backends."""
    build_info_path = PROJECT_ROOT / "primus_turbo" / "_build_info.py"
    old_content = build_info_path.read_text(encoding="utf-8") if build_info_path.exists() else None

    commit = get_commit()
    # Preserve a previously recorded commit when git is unavailable this run.
    if commit == "unknown" and old_content is not None:
        match = re.search(r'__git_commit__ = "([^"]*)"', old_content)
        if match:
            commit = match.group(1)
    build_time = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

    content = (
        "# Auto-generated by setup.py during build/install.\n"
        f'__git_commit__ = "{commit}"\n'
        f'__build_time__ = "{build_time}"\n'
        f"BUILD_CK_BACKEND = {ck_backend_enabled()}\n"
    )
    if old_content != content:
        build_info_path.write_text(content, encoding="utf-8")


def get_offload_archs():
    gpu_archs = os.environ.get("GPU_ARCHS", None)

    arch_list = []
    if gpu_archs is None or gpu_archs.strip() == "":
        arch_list = [get_gpu_arch()]
    else:
        for arch in gpu_archs.split(";"):
            arch = arch.strip().lower()
            if arch == "native":
                arch = get_gpu_arch()
            if arch not in arch_list:
                arch_list.append(arch)

    # TODO(ruibin): add JAX support for gfx1250
    if BUILD_JAX and "gfx1250" in arch_list:
        raise ValueError("The JAX backend is not supported on gfx1250.")

    # CK is unsupported on gfx1250, so a mixed build disables CK for every target.
    # Turbo remains enabled: its device kernels use per-device architecture guards.
    if "gfx1250" in arch_list and any(a in arch_list for a in ("gfx942", "gfx950")):
        warnings.warn(
            "Building for gfx1250 together with "
            f"{sorted(set(arch_list) & {'gfx942', 'gfx950'})} disables the CK backend "
            "for the whole build, including the non-gfx1250 archs. The Turbo backend "
            "remains enabled with per-device architecture guards."
        )

    macro_arch_list = []
    offload_arch_list = []
    for arch in arch_list:
        if arch in SUPPORTED_GPU_ARCHS:
            offload_arch_list.append(f"--offload-arch={arch.lower()}")
            macro_arch_list.append(f"-DPRIMUS_TURBO_{arch.upper()}")
        else:
            print(f"[WARNING] Ignoring unsupported GPU_ARCHS entry: {arch}")
    assert len(offload_arch_list) >= 1, "Primus Turbo: expected at least one --offload-arch."
    return offload_arch_list, macro_arch_list


def ck_backend_enabled():
    """Whether the CK (ck_tile) GEMM backend is compiled into this build.

    CK is requested via PRIMUS_TURBO_BUILD_CK (enabled by default), but is force-disabled
    on gfx1250 where the CK kernels are unsupported.
    """
    if not build_ck_backend():
        return False
    offload_arch_list, _ = get_offload_archs()
    return "--offload-arch=gfx1250" not in offload_arch_list


def check_hip_compiler_flag(flag):
    """Check if the HIP compiler supports a given flag."""
    import tempfile

    hipcc = _join_rocm_home("bin", "hipcc")
    with tempfile.NamedTemporaryFile(suffix=".cpp", delete=True) as f:
        f.write(b"int main() { return 0; }\n")
        f.flush()
        try:
            result = subprocess.run(
                [hipcc, flag, "-c", f.name, "-o", "/dev/null"],
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception:
            return False


def get_common_flags():
    from tools.build_utils import HIP_LIBRARY_PATH

    arch = platform.machine().lower()
    extra_link_args = [
        f"-Wl,-rpath,{HIP_LIBRARY_PATH}",
        f"-L/usr/lib/{arch}-linux-gnu",
        "-fgpu-rdc",
        "--hip-link",
        "-Xoffload-linker",
        "--allow-multiple-definition",
    ]

    cxx_flags = [
        "-O3",
        "-fvisibility=hidden",
        "-std=c++20",
        "-fgpu-rdc",
        "-Wno-unknown-warning-option",
    ]

    nvcc_flags = [
        "-O3",
        "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
        "-U__HIP_NO_HALF_OPERATORS__",
        "-U__HIP_NO_HALF_CONVERSIONS__",
        "-U__HIP_NO_BFLOAT16_OPERATORS__",
        "-U__HIP_NO_BFLOAT16_CONVERSIONS__",
        "-U__HIP_NO_BFLOAT162_OPERATORS__",
        "-U__HIP_NO_BFLOAT162_CONVERSIONS__",
        "-fno-offload-uniform-block",
        "-mllvm",
        "--lsr-drop-solution=1",
        "-mllvm",
        "-enable-post-misched=0",
        "-mllvm",
        "-amdgpu-early-inline-all=true",
        # "-mllvm",
        # "-amdgpu-function-calls=false",
        "-std=c++20",
        "-fgpu-rdc",
        "-Wno-unknown-warning-option",
    ]

    # Check and add optional compiler flags (for ROCm version compatibility)
    if check_hip_compiler_flag("-mllvm -amdgpu-coerce-illegal-types=1"):
        nvcc_flags.extend(["-mllvm", "-amdgpu-coerce-illegal-types=1"])

    # Device Archs
    offload_arch_list, macro_arch_list = get_offload_archs()
    cxx_flags += macro_arch_list
    cxx_flags += offload_arch_list  # hipcc needs --offload-arch for CK headers in .cpp files
    nvcc_flags += macro_arch_list
    nvcc_flags += offload_arch_list
    # -fgpu-rdc defers device codegen to the link, so the link needs the archs too.
    extra_link_args += offload_arch_list

    # Composable-Kernel (ck_tile) GEMM backend: define the guard macro only when built.
    if ck_backend_enabled():
        cxx_flags.append("-DBUILD_CK_BACKEND")
        nvcc_flags.append("-DBUILD_CK_BACKEND")

    # The MXFP6 packer is named *_gfx950.cu, so filter_files_by_arch drops it from a build whose offload
    # archs leave gfx950 out. Its torch entry points are ordinary .cpp and would still compile,
    # referencing symbols nothing defined, so this gates them on the same condition. Where it is built,
    # one object covers every arch in the list and its body sits behind __gfx950__.
    if "--offload-arch=gfx950" in offload_arch_list:
        cxx_flags.append("-DBUILD_MXFP6_BACKEND")
        nvcc_flags.append("-DBUILD_MXFP6_BACKEND")

    # Max Jobs
    max_jobs = int(os.getenv("MAX_JOBS", "64"))
    nvcc_flags.append(f"-parallel-jobs={max_jobs}")

    if "--offload-arch=gfx950" in nvcc_flags:
        cxx_flags.append("-DCK_TILE_USE_OCP_FP8")
        nvcc_flags.append("-DCK_TILE_USE_OCP_FP8")

    return {
        "extra_link_args": extra_link_args,
        "extra_compile_args": {
            "cxx": cxx_flags,
            "nvcc": nvcc_flags,
        },
    }


def build_kernels_extension():
    extra_flags = get_common_flags()
    extra_flags["extra_link_args"] += [
        "-shared",
        "-Wl,-soname,libprimus_turbo_kernels.so",
    ]

    kernels_sources = kernel_library_sources()

    include_dirs = [
        *native_include_dirs(),
        Path(PROJECT_ROOT / "3rdparty" / "composable_kernel" / "include"),
    ]
    return HIPExtension(
        name="libprimus_turbo_kernels",
        include_dirs=include_dirs,
        sources=kernels_sources,
        libraries=["hipblaslt", "hipblas"],
        **extra_flags,
    )


def build_torch_extension():
    if not BUILD_TORCH:
        return None

    from torch.utils.cpp_extension import CUDAExtension

    # Link and Compile flags
    extra_flags = get_common_flags()
    extra_flags["extra_link_args"] = [
        "-Wl,-rpath,$ORIGIN/../lib",
        f"-L{PROJECT_ROOT / 'primus_turbo' / 'lib'}",
        "-lprimus_turbo_kernels",
        *extra_flags.get("extra_link_args", []),
    ]

    # The binding: operator registration and tensor conversion (primus_turbo/pytorch/bindings)
    sources = all_files_in_dir(
        PROJECT_ROOT / "primus_turbo" / "pytorch" / "bindings", name_extensions=["cpp", "cc", "cu"]
    )

    return CUDAExtension(
        name="primus_turbo.pytorch._C",
        sources=sources,
        include_dirs=[
            *native_include_dirs(),
            Path(PROJECT_ROOT / "3rdparty" / "composable_kernel" / "include"),
        ],
        **extra_flags,
    )


def build_jax_extension():
    if not BUILD_JAX:
        return None

    import pybind11
    from jax import ffi

    # Link and Compile flags
    extra_flags = get_common_flags()
    extra_flags["extra_link_args"] = [
        "-Wl,-rpath,$ORIGIN/../lib",
        f"-L{PROJECT_ROOT / 'primus_turbo' / 'lib'}",
        "-lprimus_turbo_kernels",
        *extra_flags.get("extra_link_args", []),
    ]

    # The binding: XLA FFI handlers and their registration (primus_turbo/jax/bindings)
    sources = all_files_in_dir(
        PROJECT_ROOT / "primus_turbo" / "jax" / "bindings", name_extensions=["cpp", "cc", "cu"]
    )

    return HIPExtension(
        name="primus_turbo.jax._C",
        sources=sources,
        include_dirs=[
            *native_include_dirs(),
            Path(PROJECT_ROOT / "3rdparty" / "composable_kernel" / "include"),
            ffi.include_dir(),
            pybind11.get_include(),
        ],
        libraries=["hipblaslt"],
        **extra_flags,
    )


if __name__ == "__main__":
    # Initialize submodules
    check_submodules()

    # set cxx
    setup_cxx_env()

    # Build metadata
    write_build_info()

    # Extensions (hipified here; see keep_timestamps_of_unchanged_hipify_outputs)
    with keep_timestamps_of_unchanged_hipify_outputs(PROJECT_ROOT / "primus_turbo", PROJECT_ROOT / "3rdparty"):
        kernels_ext = build_kernels_extension()
        torch_ext = build_torch_extension()
        jax_ext = build_jax_extension()
    ext_modules = [kernels_ext] + [e for e in (torch_ext, jax_ext) if e is not None]

    # Entry points and Install Requires
    entry_points = {}
    install_requires = [
        "scipy",
    ]

    offload_arch_list, _ = get_offload_archs()
    cell_package_data = kernel_cell_package_data() + build_kernel_cells(offload_arch_list)

    # flydsl 0.3.4.1 does support gfx1250: the four symbols the gfx1250 kernels need
    # (rocdl.WMMA, rocdl.make_tdm_atom, rocdl.tdm_ops, rocdl.ds_load_tr16_b128) are all
    # present in it, and the gfx1250 bf16 grouped-GEMM entry points compile under it
    # (0.2.4 was also checked for correct results on gfx1250). Installed on every arch.
    #
    # A RANGE, not a pin, because an exact pin silently downgrades a co-installed
    # consumer's flydsl: aiter >= v0.1.29.post1 requires flydsl >= 0.5.0, and when
    # Primus-Turbo is installed after it, `flydsl==0.3.4.1` drags flydsl back down and
    # leaves that already-built aiter unimportable ("Unsupported `flydsl` version:
    # expected >=`0.5.0`, got `0.3.4.1`") -- a runtime failure far from its cause.
    # 0.4.* is excluded because the kernels here were never ported to or validated on
    # that line (0.2.4 -> 0.3.4.1 was #544; aiter itself skipped 0.4.2 -> 0.5.0).
    install_requires.append("flydsl>=0.3.4.1,!=0.4.*,<0.6")

    # TODO(ruibin): Triton 3.7.0 does not support gfx1250, so we skip its
    # installation when building for gfx1250.
    if "--offload-arch=gfx1250" not in offload_arch_list:
        install_requires.append("triton>=3.7.0")
    else:
        print("[Primus-Turbo Setup] Building for gfx1250; skipping triton dependency.")

    if torch_ext is not None:
        if is_package_installed("origami"):
            print("[Primus-Turbo Setup] Found optional origami installation.")
        else:
            print("[Primus-Turbo Setup] origami not found; Triton selectors will use heuristic fallback.")

    if BUILD_JAX:
        entry_points["jax_plugins"] = ["primus_turbo = primus_turbo.jax"]

    setup(
        name="primus-turbo",
        use_scm_version=True,
        description="High-performance acceleration library for large-scale model training on AMD GPUs",
        long_description=(PROJECT_ROOT / "README.md").read_text(encoding="utf-8"),
        long_description_content_type="text/markdown",
        packages=find_packages(exclude=["tests", "tests.*"]),
        # jax/lax/*.cc: compiled with hipcc on first use from the installed package (grouped_gemm_flydsl.py).
        package_data={"primus_turbo": ["lib/*.so", "jax/lax/*.cc", *cell_package_data]},
        ext_modules=ext_modules,
        cmdclass={"build_ext": TurboBuildExt.with_options(use_ninja=True)},
        entry_points=entry_points,
        install_requires=install_requires,
        extras_require=get_extras_require(),
    )
