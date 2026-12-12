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
- (2026-12-12) Device-posted SDMA a2a where the receiver's output is not in the symmetric heap: do not
  push into the peer's bank and copy bank -> out on the receiver (2 copies, fcomm 1.1-1.6x RCCL). Stage
  in the sender's own bank, have the sender's engine POLL its tile counter and FENCE the epoch into the
  receiver's flag with no COPY (signal-only piece), and let the receiver's engines POLL that flag and COPY
  from the peer's bank into the local output. Remote-read SDMA copies run at link speed on MI455X:
  zero_gemm_a2a fcomm -20..30%, op geomean +7%.
- (2026-12-12) The Zero* post kernel deals the chunk-major (chunk, peer) list round-robin over the
  queues, so with (R-1) * chunks <= Q every piece runs concurrently on its own engine; a per-link piece
  order only exists if a link's pieces share one queue, and each extra sequential piece costs ~4-6 us
  (copy drain before its FENCE). One engine per link already saturates the link (chunks 1 vs 2: same fcomm).
- (2026-12-12) a2a + GEMM when all tiles fit one wave: every tile needs every peer's segment, so
  concurrent pieces make all ~ fcomm + (R-1)/R fgemm. Stagger instead: chunk c's tiles walk the peers
  from rank + 1 + c % (R - 1), and each link sends its pieces serially on one queue in the receiver's
  order of need (needs chunks = R - 1, i.e. uneven row splits: ceil(c B / C) starts). fcomm grows by
  the per-piece fences (+15 us) but one-wave shapes gain 3-12%. Keep per-K-block address math on the
  loading wave trivial: a div/mod segment walk for A and B cost the multi-wave shapes 1-2%.
- (2026-12-12) MI455X GEMM timings drift 1-2% between sessions (same binary: 733 vs 751 us). Before
  acting on a sub-2% per-shape delta between rounds, A/B the two builds in one session (load each
  extension .so in its own process via `importlib.machinery.ExtensionFileLoader`, alternate 3x). Extra
  SALU in the 256x256x128 K loop (+40/K block on the loading waves) did not measurably cost anything.
- (2026-12-12) Zero* post kernel: the SDMA queue's rptr/wptr live in hipHostMallocCoherent memory, so a
  device load of rptr is a PCIe round trip (~1.2 us on MI455X). If each post first waits for the
  engine's done FENCE of the previous post on the same queue, the ring is already empty: skip the rptr
  ring-space poll (post 5.3 -> 4.0 us). The release fence between the wptr store and the doorbell
  costs ~0.5 us but keep it (the wptr shadow must be visible for queue preemption / restore).
- (2026-12-12) Two device-side SDMA posts that go back to back before a GEMM (e.g. send-side signals
  and receive-side pulls on separate posters / engine sets) can share one kernel launch: blocks
  [0, Qa) write poster a's queues, the rest poster b's. One post costs ~4 us of the GEMM's start
  whatever its size, so pairing saved ~4 us per zero_gemm_a2a call (+1.6% geomean). Check both pushes
  before advancing either poster's sequence number. Passing two ~300-byte arg structs by value cost
  nothing measurable and used no scratch.
- (2026-12-12) Staggered a2a + GEMM beyond one wave: a wave's tiles start together, so give each wave
  its own round of R - 1 need-ordered pieces per link (chunks = (R - 1) x waves). Two waves: -3..-13%
  (qwen3-235b 32K 258 -> 223 us). More chunks than that per wave is worse (later chunks of a wave queue
  behind earlier ones on the link); >= 3 waves gains nothing (start-up wait amortised, serial pieces
  cost ~4-5 us each). With per-peer weight segments N x K above ~32 MiB (deepseek-v3 o_proj, 56 MiB)
  the rotated peer order costs the GEMM itself 6-30 us (a wave reads several segments at once): keep
  the plain chunk-major order there.
- (2026-12-12) Do not put a need-ordered (staggered) link on two SDMA queues that alternate pieces: it
  hides the per-piece FENCE drain (fcomm -20 us) but the two copies split the link, so the head piece a
  wave waits on lands later and a2a_gemm got 3-10% slower on one-wave shapes. Keep one copy in flight
  per link; arrival order matters more than total transfer time there.
