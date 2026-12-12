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
- (2026-12-12) Upstream HipKittens CDNA5 `kittens::mma_ABt` holds A across a zigzag row when
  `D::width >= D::height` and sets `A_reuse` — not the hold-B order of a hand-written loop; keep an old
  order with `mma_ABt_base<false, false>`. Porting to upstream `kittens::load` shrank the 256x256x32 K
  loop from ~380 to ~330 instructions (+1.3% plain tile, -14 VGPR). Score such rounds per kernel: the
  GEMM+RS kernel (12.6k instructions, mostly RsEpilogue) lost 3% under the same K-loop change, in
  both WMMA orders, so the rs op term is not a proxy for the mainloop.
- (2026-12-12) To reach upstream HipKittens gfx1250 GEMM performance, port the rung (12_gemm_two_waves)
  whole instead of re-deriving it step by step: single-variable rounds toward it stalled on noise in
  a side kernel, the direct port gave +87.5% op geomean in one round and matched upstream (with its
  4x4 cluster) without the cluster. For row-major C, compute C^T = B A^T: the col_l accumulator then
  holds 8 consecutive columns of a row per lane, and upstream's column-major staged epilogue applies
  unchanged. K tails need no special path: round the block count up and let TDM bounds read zero.
- (2026-12-12) In the rocm10.3.0a20261117 gfx1250 image, `rocprofv3 --kernel-trace` aborts at start-up
  under torch ("api registration failed with error code 16"). `torch.profiler` with
  `ProfilerActivity.CUDA` and `key_averages()` gives per-kernel device times instead.
