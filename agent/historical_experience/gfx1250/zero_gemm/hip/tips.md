# Tips: zero_gemm / HIP (HipKittens-derived tile) / gfx1250

- (2026-12-11) Read the ISA of the mainloop before tuning anything: with operand loads written ahead of
  `wmma` in source, the AMDGPU scheduler still sinks each `ds_load_b128` pair to just before its first
  WMMA and reuses one fragment register, so every few WMMAs wait out a full LDS round trip
  (`s_wait_dscnt 0x0` before each WMMA group). A `__builtin_amdgcn_sched_barrier(0)` between a slab's
  fragment loads and its WMMAs keeps all reads ahead; the waitcnt pass then releases the WMMA groups
  with decreasing `s_wait_dscnt` counts. 256x256x32 tile, 8 waves: +21% op geomean, +55 VGPRs (380).
- Kernel resources without a rebuild flag: dump `.hip_fatbin` from the extension .so with
  `llvm-objcopy`, split it at each `__CLANG_OFFLOAD_BUNDLE__` magic (one bundle per TU), unbundle the
  gfx1250 code object with `clang-offload-bundler`, then `llvm-readelf --notes` (vgpr_count, LDS,
  spills) and `llvm-objdump -d --mcpu=gfx1250` (campaign script `resource_usage.py`).
