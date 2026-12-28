#!/bin/bash
# Runs an install of Primus-Turbo with the extensions an earlier run built from the same inputs, when
# BUILD_CACHE_DIR has them, and stores the ones it builds otherwise. That skips the build, most of it the
# -fgpu-rdc device link, which ccache cannot cache.
#
#   GPU_ARCHS=... PRIMUS_TURBO_FRAMEWORK=... BUILD_CACHE_DIR=... build_cache.sh pip3 install -e . ...
#
# Run from the repository root. Any failure of the cache leaves the install to build as if there were none.
set -euo pipefail

# Everything that reaches the extensions. It runs as a condition, where set -e does not apply, so its
# commands are chained: a key that misses one of them would match builds it must not.
build_key() {
  {
    # Tree, blob and submodule commit ids of the build inputs and of this script. They are content
    # addressed, so a PR that changes none of them has the key of the main commit it is merged into.
    git ls-tree HEAD -- 3rdparty setup.py pyproject.toml requirements.txt .gitmodules primus_turbo/kernels/_cell.py \
      tools/__init__.py tools/build_ext.py tools/build_utils.py tools/patch.py .github/scripts/build_cache.sh &&
      # The native sources, wherever in the package they are, and the manifests that make them compile units
      # (primus_turbo/kernels/_cell.py: NATIVE_SUFFIXES, native_units).
      git ls-tree -r HEAD -- primus_turbo |
      grep -P '\.(c|cc|cpp|cxx|cu|h|hpp|cuh|hip|inc)$|/(manifest|component)\.yaml$' &&
      # The build switches, and where setup.py looks for the compiler and the libraries.
      env | LC_ALL=C sort |
      awk '/^(GPU_ARCHS|PRIMUS_TURBO_[A-Z_]+|CC|CXX|[A-Z]*FLAGS|HIPCC_[A-Z_]+|(ROCM|MPI|ROCSHMEM)_[A-Z_]+|IMAGE)=/' &&
      # The compiler and the libraries the extensions compile against come from the image.
      hipcc --version &&
      python3 -c 'import sys, sysconfig; print(sys.version, sysconfig.get_config_var("EXT_SUFFIX"))' &&
      if [[ ${PRIMUS_TURBO_FRAMEWORK} == *PYTORCH* ]]; then
        python3 -c 'import torch; print("torch", torch.__version__, torch.version.git_version, torch.version.hip)'
      fi &&
      if [[ ${PRIMUS_TURBO_FRAMEWORK} == *JAX* ]]; then
        python3 -c 'import jax, jaxlib, pybind11; print("jax", jax.__version__, jaxlib.__version__, pybind11.__version__)'
      fi
  } | sha256sum | cut -c1-32
}

# restore and save run as conditions too: every step checks its own status.
restore() {
  [[ -n ${key} && -f ${entry}/COMPLETE ]] || return 1
  # A copy in the workspace, checked there: prune in another job may delete the entry meanwhile.
  rm -rf "${prebuilt}" && mkdir -p build && cp -r "${entry}" "${prebuilt}" || return 1
  (cd "${prebuilt}" && sha256sum --quiet --strict -c SHA256SUMS) || return 1
  # The marker's mtime is the entry's last use, which prune goes by.
  touch "${entry}/COMPLETE" || true
}

save() {
  # Only runs on main store builds: a PR controls what it would store, and under which key.
  [[ ${GITHUB_REF:-} == refs/heads/main && -n ${key} ]] || return 0
  local so bad
  if [[ -e ${entry} ]]; then
    (cd "${entry}" && sha256sum --quiet --strict -c SHA256SUMS > /dev/null 2>&1) && return 0
    # A damaged entry, which restore keeps missing: move it out of the way of this build's.
    bad=$(mktemp -u "${BUILD_CACHE_DIR}/.tmp-${key}-XXXXXX") && mv -T "${entry}" "${bad}" 2> /dev/null && rm -rf "${bad}"
  fi
  mkdir -p "${BUILD_CACHE_DIR}" || return 1
  tmp=$(mktemp -d "${BUILD_CACHE_DIR}/.tmp-${key}-XXXXXX") || return 1
  trap 'rm -rf "${tmp}"' EXIT
  # Laid out as TurboBuildExt.get_ext_filename names them, for PRIMUS_TURBO_PREBUILT_DIR.
  cp primus_turbo/lib/libprimus_turbo_kernels.so "${tmp}/" || return 1
  for so in primus_turbo/*/_C*.so; do
    mkdir -p "${tmp}/$(dirname "${so}")" && cp "${so}" "${tmp}/${so}" || return 1
  done
  (cd "${tmp}" && find . -type f -name '*.so' -print0 | xargs -0 sha256sum > SHA256SUMS) || return 1
  touch "${tmp}/COMPLETE" || return 1
  # Renaming is atomic: readers never see a partial entry. When a concurrent job stored the same key
  # first, the rename fails on the non-empty directory and the trap removes this copy.
  if mv -T "${tmp}" "${entry}" 2> /dev/null; then
    echo "Stored the build in ${entry}"
  elif [[ ! -f ${entry}/COMPLETE ]]; then
    return 1
  fi
  prune
}

prune() {
  # Temporary directories of jobs that died, entries unused for 7 days, and the least recently used
  # beyond 20 entries.
  find "${BUILD_CACHE_DIR}" -mindepth 1 -maxdepth 1 -name '.tmp-*' -mmin +180 -exec rm -rf {} + || true
  find "${BUILD_CACHE_DIR}" -mindepth 2 -maxdepth 2 -name COMPLETE -mtime +7 -printf '%h\0' | xargs -0r rm -rf || true
  find "${BUILD_CACHE_DIR}" -mindepth 2 -maxdepth 2 -name COMPLETE -printf '%T@ %h\n' | sort -rn |
    tail -n +21 | cut -d' ' -f2- | xargs -r -d '\n' rm -rf || true
}

: "${BUILD_CACHE_DIR:?}" "${GPU_ARCHS:?}" "${PRIMUS_TURBO_FRAMEWORK:?}"
# Taken before the install, whose dependencies change what it sees.
key=$(build_key) || key=
entry=${BUILD_CACHE_DIR}/${key}
prebuilt=${PWD}/build/prebuilt
if restore; then
  echo "Build cache hit: ${entry}"
  PRIMUS_TURBO_PREBUILT_DIR=${prebuilt} "$@"
else
  echo "Build cache miss: ${key:-no key}"
  rm -rf "${prebuilt}"
  # ccache misses an edit of a header only the device passes include (hipcc's depfile leaves it out): a build
  # to be stored compiles everything itself.
  [[ ${GITHUB_REF:-} != refs/heads/main ]] || export CCACHE_RECACHE=1
  "$@"
  # In a subshell, whose exit runs the trap that removes the temporary entry.
  (save) || echo "::warning::Could not store the build in ${BUILD_CACHE_DIR}; later runs will build it again"
fi
