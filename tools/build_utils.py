###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import contextlib
import hashlib
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import setuptools

# Use the vendored hipify_torch submodule; no separate install needed.
_HIPIFY_VENDOR_DIR = Path(__file__).resolve().parent.parent / "3rdparty" / "hipify_torch"
if _HIPIFY_VENDOR_DIR.is_dir() and str(_HIPIFY_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_HIPIFY_VENDOR_DIR))

try:
    from hipify_torch.hipify_python import hipify
except ImportError as exc:
    raise RuntimeError(
        "hipify_torch is required to build primus_turbo but was not found.\n"
        "It is vendored as a git submodule; initialize it with:\n"
        "  git submodule sync && git submodule update --init --recursive"
    ) from exc

from primus_turbo.common.logger import logger

try:
    import torch  # noqa: F401

    from .patch import patch_torch_extension
except ImportError:
    warnings.warn("PyTorch not found, skip patch_torch_extension.", ImportWarning)
else:
    # TODO: pytorch version check
    patch_torch_extension()


def is_package_installed(package_name):
    """Check if a package is properly installed (not just a namespace ghost).

    Uses importlib.metadata to verify the package has real distribution
    metadata registered with pip, avoiding false positives from leftover
    empty directories that Python treats as implicit namespace packages.
    """
    try:
        importlib.metadata.distribution(package_name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def is_rocm_sdk_devel_installed():
    return is_package_installed("rocm_sdk_devel")


def rocm_sdk_devel_library_home():
    if is_package_installed("rocm_sdk_devel"):
        from rocm_sdk._devel import get_devel_root

        try:
            return get_devel_root()
        except PermissionError:
            # get_devel_root() also links per-ISA device files into the expanded tree, which needs
            # write access to the environment; a read-only one still has what the build needs.
            import _rocm_sdk_devel

            return os.path.dirname(_rocm_sdk_devel.__file__)

    else:
        return None


def _rocm_fallback_library_home():
    rocm_library_home = rocm_sdk_devel_library_home()

    return rocm_library_home if rocm_library_home is not None else "/opt/rocm"


ROCM_FALLBACK_LIBRARY_HOME = _rocm_fallback_library_home()


@dataclass
class Library:
    name: str
    include_dirs: List[str]
    libraries: List[str]
    library_dirs: List[str]
    extra_link_args: List[str]


def _guess_library_home(exec_names: Optional[List[str]] = None) -> Optional[str]:
    if exec_names is None:
        exec_names = []

    all_exec_paths = []
    for execute_name in exec_names:
        exec_home = shutil.which(execute_name)
        if exec_home is not None:
            exec_home = os.path.dirname(os.path.dirname(os.path.realpath(exec_home)))
            all_exec_paths.append(exec_home)

    if len(all_exec_paths) > 1:
        return all_exec_paths[0]


def _find_library_home(
    env_names: List[str],
    exec_names: Optional[List[str]] = None,
    fallback_path: Optional[str] = None,
) -> Optional[str]:
    lib_home = None
    for env in env_names:
        lib_home = lib_home or os.getenv(env)
        if lib_home:
            break

    # 1. specified by user, warning if not exist
    if lib_home:
        if not os.path.exists(lib_home):
            lib_home = None
            warnings.warn(f"Not found library dir at {lib_home}")
        return lib_home

    # 2. lib_home must be None, so guess from executable
    lib_home = _guess_library_home(exec_names)

    # 3. use fallback path when guess failed
    if lib_home is None:
        if fallback_path and os.path.exists(fallback_path):
            lib_home = fallback_path

    return lib_home


def find_rocm_home() -> Optional[str]:
    """Find the ROCm install path."""

    rocm_home = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")
    if rocm_home is None:
        # Support for TheRock rocm-sdk-core
        spec = importlib.util.find_spec("_rocm_sdk_core")
        if spec is not None and spec.origin is not None:
            rocm_home = str(Path(spec.origin).parent.resolve())

    if rocm_home is None:
        hipcc_path = shutil.which("hipcc")
        if hipcc_path is not None:
            rocm_home = os.path.dirname(os.path.dirname(os.path.realpath(hipcc_path)))
            if os.path.basename(rocm_home) == "hip":
                rocm_home = os.path.dirname(rocm_home)
        else:
            fallback_path = ROCM_FALLBACK_LIBRARY_HOME
            if os.path.exists(fallback_path):
                rocm_home = fallback_path
    if rocm_home:
        logger.warning("No ROCm runtime is found, using ROCM_HOME='%s'", rocm_home)
    return rocm_home


def _join_rocm_home(*paths) -> str:
    return os.path.join(find_rocm_home(), *paths)


HIP_HOME: Path = _join_rocm_home("hip")
HIP_LIBRARY_PATH = os.path.join(HIP_HOME, "lib")
HIP_INCLUDE_PATH = os.path.join(HIP_HOME, "include")


def _hipify_outputs(roots) -> dict:
    """(mtime_ns, content digest) of every hipify output (``*_hip.*``, ``*.hip``) under ``roots``."""
    outputs = {}
    for root in roots:
        for dirpath, _, filenames in os.walk(root):
            for filename in filenames:
                stem, ext = os.path.splitext(filename)
                if ext == ".hip" or stem.endswith("_hip"):
                    path = os.path.join(dirpath, filename)
                    with open(path, "rb") as f:
                        digest = hashlib.sha1(f.read()).hexdigest()
                    outputs[path] = (os.stat(path).st_mtime_ns, digest)
    return outputs


@contextlib.contextmanager
def keep_timestamps_of_unchanged_hipify_outputs(*roots):
    """Give back their old timestamp to hipify outputs that end up with their old content.

    The kernels library is hipified with the vendored hipify and the PyTorch extension with the
    copy bundled with torch. The two write a few shared headers (e.g. composable_kernel's) with
    different content, so each build rewrites them twice and ends with the same content as the
    build before -- but with a new timestamp, which makes ninja recompile every object that
    includes them.
    """
    before = _hipify_outputs(roots)
    yield
    for path, (mtime_ns, digest) in _hipify_outputs(roots).items():
        old = before.get(path)
        if old is not None and old[1] == digest and old[0] != mtime_ns:
            os.utime(path, ns=(os.stat(path).st_atime_ns, old[0]))


def HIPExtension(name, sources, *args, **kwargs):
    library_dirs = kwargs.get("library_dirs", [])
    library_dirs += [HIP_LIBRARY_PATH]
    kwargs["library_dirs"] = library_dirs

    libraries = kwargs.get("libraries", [])
    libraries.append("amdhip64")
    kwargs["libraries"] = libraries

    include_dirs = kwargs.get("include_dirs", [])

    build_dir = os.getcwd()
    hipify_result = hipify(
        project_directory=build_dir,
        output_directory=build_dir,
        header_include_dirs=include_dirs,
        includes=[os.path.join(build_dir, "*")],
        extra_files=[os.path.abspath(s) for s in sources],
        show_detailed=True,
        is_pytorch_extension=True,
        hipify_extra_files_only=True,
    )

    hipified_sources = set()
    for source in sources:
        s_abs = os.path.abspath(source)
        hipified_s_abs = (
            hipify_result[s_abs].hipified_path
            if (s_abs in hipify_result and hipify_result[s_abs].hipified_path is not None)
            else s_abs
        )
        hipified_sources.add(os.path.relpath(hipified_s_abs, build_dir))

    sources = list(hipified_sources)

    include_dirs += [HIP_INCLUDE_PATH]
    kwargs["include_dirs"] = include_dirs

    kwargs["language"] = "c++"

    dlink_libraries = kwargs.get("dlink_libraries", [])
    dlink = kwargs.get("dlink", False) or dlink_libraries
    if dlink:
        extra_compile_args = kwargs.get("extra_compile_args", {})

        extra_compile_args_dlink = extra_compile_args.get("nvcc_dlink", [])
        extra_compile_args_dlink += ["-dlink"]
        extra_compile_args_dlink += [f"-L{x}" for x in library_dirs]
        extra_compile_args_dlink += [f"-l{x}" for x in dlink_libraries]
        extra_compile_args_dlink += ["-dlto"]

        extra_compile_args["nvcc_dlink"] = extra_compile_args_dlink

        kwargs["extra_compile_args"] = extra_compile_args

    return setuptools.Extension(name, sources, *args, **kwargs)


def find_mpi_home():
    return _find_library_home(
        ["MPI_HOME", "MPI_PATH", "MPI_DIR"],
        ["mpirun", "mpicc", "ompi_info"],
        fallback_path="/opt/rocm/ompi",
    )


def find_rocshmem_home():

    def _rocshmem_fallback_library_home():
        rocshmem_library_home = rocm_sdk_devel_library_home()

        return rocshmem_library_home if rocshmem_library_home is not None else "/opt/rocm/rocshmem"

    return _find_library_home(
        ["ROCSHMEM_HOME", "ROCSHMEM_PATH", "ROCSHMEM_DIR"], fallback_path=_rocshmem_fallback_library_home()
    )


def _default_library_search_dirs() -> List[str]:
    library_dirs = []
    for env_name in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        library_dirs.extend(path for path in os.getenv(env_name, "").split(os.pathsep) if path)

    multiarch = sysconfig.get_config_var("MULTIARCH")
    if multiarch:
        library_dirs.extend([f"/usr/lib/{multiarch}", f"/lib/{multiarch}"])

    library_dirs.extend(["/usr/local/lib", "/usr/lib", "/lib"])
    return library_dirs


def _find_linkable_library(name: str, library_dirs: List[str]) -> Optional[Path]:
    candidates = []
    for library_dir in [*library_dirs, *_default_library_search_dirs()]:
        if not library_dir:
            continue
        lib_dir = Path(library_dir)
        candidates.extend(
            [
                lib_dir / f"lib{name}.so",
                lib_dir / f"lib{name}.a",
            ]
        )
        candidates.extend(sorted(lib_dir.glob(f"lib{name}.so.*")))

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def find_rocshmem_library() -> Library:
    rocshmem_home = find_rocshmem_home()
    mpi_home = find_mpi_home()
    if rocshmem_home is None or mpi_home is None:
        warnings.warn(
            "rocSHMEM or MPI library is not found, internode of DeepEP will be disabled. Please set 'MPI_HOME' and 'ROCSHMEM_HOME' env variables and reinstall."
        )
        return None

    rocshmem_home = Path(rocshmem_home).resolve()
    mpi_home = Path(mpi_home).resolve()

    rocshmem_library_dir = str(rocshmem_home / "lib")
    rocshmem_include_dir = str(rocshmem_home / "include")
    mpi_library_dir = str(mpi_home / "lib")
    mpi_include_dir = str(mpi_home / "include")
    library_dirs = [rocshmem_library_dir, mpi_library_dir]
    extra_link_args = [
        f"-Wl,-rpath,{rocshmem_library_dir}",
        "-l:librocshmem.a",
        "-fgpu-rdc",
        "--hip-link",
        "-lamdhip64",
        "-lhsa-runtime64",
        "-l:libmpi.so",
        f"-Wl,-rpath,{mpi_library_dir}",
        "-libverbs",
        "-lmlx5",
    ]
    ionic_library = _find_linkable_library("ionic", library_dirs)
    if ionic_library is not None:
        extra_link_args.extend([str(ionic_library), f"-Wl,-rpath,{ionic_library.parent}"])

    rocshmem_library = Library(
        name="rocshmem",
        libraries=[],
        library_dirs=library_dirs,
        include_dirs=[rocshmem_include_dir, mpi_include_dir],
        extra_link_args=extra_link_args,
    )
    return rocshmem_library


def _needed_sonames(path: Path) -> List[str]:
    try:
        out = subprocess.run(["readelf", "-d", str(path)], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", out)


def find_hsakmt_library() -> Optional[Library]:
    """The KFD thunk for the kernel-driven SDMA queues (csrc/pytorch/runtime/sdma_queue.cpp).

    ROCm ships it only as a static library, and it calls libdrm and libnuma. Those are linked by the sonames
    ROCr (libhsa-runtime64) itself needs -- TheRock renames them, e.g. librocm_sysdeps_drm.so.2 -- so the
    copies ROCr has loaded serve both and no rpath is needed. Its symbols stay out of the extension's exports:
    ROCr carries its own copy."""
    rocm_home = find_rocm_home()
    if rocm_home is None:
        return None
    lib_dir = Path(rocm_home) / "lib"
    if (
        not (lib_dir / "libhsakmt.a").exists()
        or not (Path(rocm_home) / "include" / "hsakmt" / "hsakmt.h").exists()
    ):
        warnings.warn(
            f"libhsakmt.a or hsakmt/hsakmt.h is not found under {rocm_home}, the kernel-driven SDMA queues "
            "(PRIMUS_TURBO_MEGA_MOE_SDMA) will be disabled."
        )
        return None
    hsa_runtime = next(iter(sorted(lib_dir.glob("libhsa-runtime64.so*"))), None)
    needed = _needed_sonames(hsa_runtime.resolve()) if hsa_runtime is not None else []
    search_dirs = [str(lib_dir), str(lib_dir / "rocm_sysdeps" / "lib"), *_default_library_search_dirs()]
    extra_link_args = [f"-L{lib_dir}", "-l:libhsakmt.a", "-Wl,--exclude-libs,libhsakmt.a"]
    for dep in ("drm", "numa"):
        soname = next((n for n in needed if re.fullmatch(rf"lib(rocm_sysdeps_)?{dep}\.so(\.\d+)*", n)), None)
        found = next((Path(d) / soname for d in search_dirs if soname and (Path(d) / soname).exists()), None)
        if found is None:
            warnings.warn(
                f"the lib{dep} that ROCr links ({soname or 'not in its NEEDED list'}) is not found, the "
                "kernel-driven SDMA queues (PRIMUS_TURBO_MEGA_MOE_SDMA) will be disabled."
            )
            return None
        extra_link_args += [f"-L{found.parent}", f"-l:{soname}"]
    return Library(
        name="hsakmt",
        libraries=[],
        library_dirs=[],
        include_dirs=[],
        extra_link_args=extra_link_args,
    )


def get_gpu_arch(gpu_id: int = 0) -> str:
    GPU_ARCH_PATTERN = re.compile(r"Name:\s*(gfx\d+\w*)")
    try:
        result = subprocess.run(
            ["rocminfo"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        raise RuntimeError("rocminfo not found. Please ensure ROCm is installed.") from None
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"rocminfo failed: {e.stderr}") from e

    matches = GPU_ARCH_PATTERN.findall(result.stdout)

    if not matches:
        raise RuntimeError("No gfx architecture found in rocminfo output.")
    if gpu_id >= len(matches):
        raise IndexError(f"gpu_id {gpu_id} out of range (found {len(matches)} GPUs).")

    return matches[gpu_id].lower()


def build_ck_backend():
    """Whether to build the Composable-Kernel (ck_tile) GEMM backend.

    Controlled by the PRIMUS_TURBO_BUILD_CK env var:
      * unset                              -> enabled by default
      * "0"/"false"/"off"/"" (empty)  -> disabled
      * any other value                    -> enabled
    """
    val = os.environ.get("PRIMUS_TURBO_BUILD_CK")
    if val is None:
        return True
    return val.strip().lower() not in ("0", "false", "off", "")
