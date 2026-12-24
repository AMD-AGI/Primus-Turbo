#!/bin/bash
# Build of gemm/gfx950/fp8_rowwise_ck, run by `python -m primus_turbo.kernels build` in the
# Cell directory. The flags are those setup.py gives the CK sources of csrc/kernels, for one arch.
set -euo pipefail

CK="$THIRD_PARTY/composable_kernel/include"
if [ ! -f "$CK/ck_tile/ops/gemm_quant.hpp" ]; then
    echo "needs the Composable Kernel headers: the 3rdparty/composable_kernel submodule of a source checkout ($CK)" >&2
    exit 1
fi

# -Bsymbolic: the kernels and the factory are exported weak symbols with the names production's
# library also exports (same templates, same namespace). Without it this library's own launches
# would bind to whichever copy the process loaded first.
# shellcheck disable=SC2086  # ARCH_FLAGS is a list of flags
"$HIPCC" $ARCH_FLAGS -O3 -std=c++20 -fPIC -shared -fvisibility=hidden \
    -D__HIP_PLATFORM_AMD__=1 -DUSE_ROCM=1 -DCUDA_HAS_FP16=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 \
    -U__HIP_NO_HALF_OPERATORS__ -U__HIP_NO_HALF_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT16_OPERATORS__ -U__HIP_NO_BFLOAT16_CONVERSIONS__ \
    -U__HIP_NO_BFLOAT162_OPERATORS__ -U__HIP_NO_BFLOAT162_CONVERSIONS__ \
    -fno-offload-uniform-block -mllvm --lsr-drop-solution=1 -mllvm -enable-post-misched=0 \
    -mllvm -amdgpu-early-inline-all=true -Wno-unknown-warning-option \
    -DBUILD_CK_BACKEND -DCK_TILE_USE_OCP_FP8 -DPRIMUS_TURBO_GFX950 -DPRIMUS_TURBO_CK_GEMM_E4M3_BF16_ONLY \
    -I"$COMMON/hip/base" -I"$COMMON/hip/ck_gemm" -I"$CK" -I"$ROCM_HOME/include" -Isrc \
    -Wl,-Bsymbolic \
    src/gemm.cu "$COMMON/hip/ck_gemm/ck_gemm_kernel_instance_factory.cu" \
    "$COMMON/hip/ck_gemm/instantiations/ck_gemm_kernel_fp8_e4m3_bf16_gfx950.cu" \
    -o "$OUT/libgemm_fp8_rowwise_ck.so" -L"$ROCM_HOME/lib" -lamdhip64
