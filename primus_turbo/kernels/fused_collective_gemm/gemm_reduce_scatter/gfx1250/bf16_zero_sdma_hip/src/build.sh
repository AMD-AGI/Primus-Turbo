#!/bin/bash
# Build of gemm_reduce_scatter/gfx1250/bf16_zero_sdma_hip, run by `python -m primus_turbo.kernels build` in the Cell directory: the Zero*
# SDMA poster, the collective GEMMs and the C entry (src/c_api.cu) in one library of its own. The
# compile flags are those setup.py gives the device sources of the package, for one arch; the link
# is setup.py's zero_link_args(): the KFD thunk (libhsakmt.a, which creates the SDMA user queues)
# linked statically with its symbols hidden (ROCr carries its own copy), and what it needs.
set -euo pipefail

HK="$THIRD_PARTY/hipkittens/include"
if [ ! -f "$HK/cdna5/includes.cuh" ]; then
    echo "needs the HipKittens headers: the 3rdparty/hipkittens submodule of a source checkout ($HK)" >&2
    exit 1
fi
THUNK=""
for lib in "$ROCM_HOME/lib" /opt/rocm/lib; do
    if [ -f "$lib/libhsakmt.a" ]; then THUNK="$lib"; break; fi
done
if [ -z "$THUNK" ]; then
    echo "needs the KFD thunk: no libhsakmt.a in \$ROCM_HOME/lib ($ROCM_HOME/lib) or /opt/rocm/lib" >&2
    exit 1
fi
SYSDEPS="$THUNK/rocm_sysdeps/lib"

OPTIONAL=()
probe="$OUT/probe.cpp"
echo 'int main() { return 0; }' > "$probe"
if "$HIPCC" -mllvm -amdgpu-coerce-illegal-types=1 -c "$probe" -o /dev/null 2> /dev/null; then
    OPTIONAL+=(-mllvm -amdgpu-coerce-illegal-types=1)
fi
rm -f "$probe"

# -Bsymbolic: production's library exports kernels and functions of the same names (same templates,
# same namespaces). Without it this library's calls would bind to whichever copy the process loaded
# first. Only zero_symbol is exported (-fvisibility=hidden, src/c_api.cu).
# shellcheck disable=SC2086  # ARCH_FLAGS is a list of flags
"$HIPCC" $ARCH_FLAGS -O3 -std=c++20 -fPIC -shared -fvisibility=hidden \
    -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 \
    -U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT16_OPERATORS__ -U__HIP_NO_BFLOAT16_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT162_OPERATORS__ -U__HIP_NO_BFLOAT162_CONVERSIONS__ \
    -fno-offload-uniform-block -mllvm --lsr-drop-solution=1 -mllvm -enable-post-misched=0 \
    -mllvm -amdgpu-early-inline-all=true "${OPTIONAL[@]}" -Wno-unknown-warning-option \
    -DKITTENS_CDNA4 -DPRIMUS_TURBO_GFX1250 -DBUILD_ZERO_BACKEND \
    -I"$HK" -Isrc -I"$COMMON/hip/base" -I"$COMMON/hip/sdma" -I"$COMMON/hip/sdma_poster" \
    -I"$GROUP_COMMON/hip/zero_gemm" \
    -Wl,-Bsymbolic \
    src/c_api.cu "$COMMON/hip/sdma_poster/zero_collective.cu" \
    "$GROUP_COMMON/hip/zero_gemm/collective/gfx1250/zero_collective_gemm.cu" \
    -x none "$THUNK/libhsakmt.a" -L"$SYSDEPS" -Wl,-rpath,"$SYSDEPS" -ldrm -ldrm_amdgpu -lnuma \
    -Wl,--exclude-libs,libhsakmt.a \
    -o "$OUT/libzero_collective_gemm.so"
