#!/bin/bash
# Build of ep_dispatch_combine/gfx1250/bf16_zero_sdma_hip, run by `python -m primus_turbo.kernels build` in the
# Cell directory: libzero_ep.so in $OUT, from ZeroEP (ep/zero_ep.cu of moe/_common/hip/zero_ep, one
# translation unit with its headers) and the C entry (src/c_api.cu). The compile flags are those setup.py gives the device sources
# of the package, for one arch. The SDMA queues are created through the KFD thunk: the static libhsakmt,
# linked with its symbols hidden (ROCr carries its own copy, and an exported one here would interpose on
# it), and the libraries it needs, as setup.py's zero_link_args() links the package.
set -euo pipefail

KMT=""
for lib in "$ROCM_HOME/lib" "$ROCM_HOME/../_rocm_sdk_devel/lib" /opt/rocm/lib; do
    if [ -f "$lib/libhsakmt.a" ]; then KMT="$lib"; break; fi
done
if [ -z "$KMT" ]; then
    echo "needs the static KFD thunk libhsakmt.a (looked in $ROCM_HOME/lib and /opt/rocm/lib)" >&2
    exit 1
fi
SYSDEPS="$KMT/rocm_sysdeps/lib"
LINK=("$KMT/libhsakmt.a" -Wl,--exclude-libs,libhsakmt.a)
if [ -d "$SYSDEPS" ]; then LINK+=(-L"$SYSDEPS" -Wl,-rpath,"$SYSDEPS"); fi
LINK+=(-ldrm -ldrm_amdgpu -lnuma)

OPTIONAL=()
probe="$OUT/probe.cpp"
echo 'int main() { return 0; }' > "$probe"
if "$HIPCC" -mllvm -amdgpu-coerce-illegal-types=1 -c "$probe" -o /dev/null 2> /dev/null; then
    OPTIONAL+=(-mllvm -amdgpu-coerce-illegal-types=1)
fi
rm -f "$probe"

# -Bsymbolic: the kernels are exported weak symbols with the names production's library also exports
# (same templates, same namespace). Without it this library's own launches would bind to whichever copy
# the process loaded first.
# shellcheck disable=SC2086  # ARCH_FLAGS is a list of flags
"$HIPCC" $ARCH_FLAGS -O3 -std=c++20 -fPIC -shared -fvisibility=hidden \
    -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 \
    -U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT16_OPERATORS__ -U__HIP_NO_BFLOAT16_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT162_OPERATORS__ -U__HIP_NO_BFLOAT162_CONVERSIONS__ \
    -fno-offload-uniform-block -mllvm --lsr-drop-solution=1 -mllvm -enable-post-misched=0 \
    -mllvm -amdgpu-early-inline-all=true "${OPTIONAL[@]}" -Wno-unknown-warning-option \
    -DPRIMUS_TURBO_GFX1250 -Isrc -I"$COMMON/hip/base" -I"$COMMON/hip/sdma" \
    -I"$GROUP_COMMON/hip/zero_ep" -I"$ROCM_HOME/include" \
    -Wl,-Bsymbolic \
    "$GROUP_COMMON/hip/zero_ep/ep/zero_ep.cu" src/c_api.cu -o "$OUT/libzero_ep.so" -x none "${LINK[@]}"
