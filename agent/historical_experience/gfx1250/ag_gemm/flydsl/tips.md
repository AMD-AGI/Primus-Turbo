# Tips: ag_gemm / FlyDSL / gfx1250

- (2026-12-01, ROCm 7.18 / torch rocm10.3 image) Host-issued P2P SDMA with one HIP stream per peer is
  fragile: ROCclr picks the engine per copy from hsa_amd_memory_copy_engine_status' free mask; after
  the first unsynchronized back-to-back calls it reports all engines free while copies are queued, so
  every stream lands on engine 0x1 for the rest of the process (32 MB x 3 peers: 152 → 210-280 µs).
  Benchmarks that sync between calls never see it; training does. Check with AMD_LOG_LEVEL=4 on one
  rank: grep "Assigned SDMA engine ... valid_mask=0xffff" for every stream = collapsed.
- Fix: hipMemcpyBatchAsync on ONE stream with the same source for all peers → ROCclr "HSA BatchCopy
  Broadcast" (one source read, one command per chunk); flags as a second batch (same epoch source →
  one broadcast). Stable before/after bursts. attrs: srcAccessOrder=Stream, flags=0x100 (PreferCE).
- (2026-12-01) MI455X GEMM time depends on the input data through power: a bf16 GEMM over zeros runs
  up to 25% faster than over N(0, 0.02) (70b gate_up 32k hipBLASLt 2617 vs 3281 µs). Never time a GEMM
  on torch.empty / zero buffers; fill operands (and symmetric banks the kernel reads) with real data.
  Sanity check: serial (AG then GEMM) must ≈ gemm + ag.
- (2026-12-01) Each SDMA broadcast command costs ~11 µs fixed (data) / ~8 µs (8-byte flags) on top of
  bandwidth (~1.57 TB/s egress). For AG+GEMM over 4 ranks, 2 chunks per peer beat 4 (+2.7% geomean,
  fcomm -38 µs); 1 and 8 are worse. Short GEMMs (70b qkv 16k, 300 µs) slightly prefer 4.
- (2026-12-01, tas-20261201 image) torch.distributed.destroy_process_group can SIGSEGV at exit with
  RCCL alone (2/6 processes, no Primus code). A crashing multi-rank test is not by itself a bug in the op;
  rerun / compare against an RCCL-only process before chasing it.
- Benches with a `--knob` flag: default it to None and forward only when given, or a changed op default
  is silently not measured.
- (2026-12-01) CU-driven P2P on MI455X is capped per CU, not by the links: a workgroup copying to a peer
  through VGPRs gets ~8-13 GB/s whatever the cache policy or loads in flight (pull ~8.7 GB/s, local
  copy ~70 GB/s), so 32 pushing workgroups reach only ~0.36 TB/s. TDM (tensor load to LDS, then
  system-scope tensor store to the peer, ~32-38 KB per wave) gives ~30-38 GB/s per workgroup; egress
  saturates at ~1.3-1.6 TB/s with ~48-64 workgroups. Emit `s_wait_xcnt 0` after each TDM op and store
  the ready flag only after `tensor_wait(0)` + barrier.
- (2026-12-01) FlyDSL's disk cache (FLYDSL_RUNTIME_CACHE_DIR) keys a `@flyc.jit` launcher on its own
  source plus same-directory globals it names directly. Edits to helpers called only from the nested
  `@flyc.kernel` (e.g. an `@ASTRewriter.transform` push loop) or living in another directory
  (`mega/gfx1250/prims.py`, `gemm_nt_tile.py`) do NOT invalidate it: tests and benches silently run
  the old binary. Use a cache dir keyed on a hash of all sources (or a fresh dir) for every run;
  symptom: a "changed" kernel reproducing the previous round's numbers to the µs.
- (2026-12-01) A CU's remote egress is capped at ~35-37 GB/s with TDM: storing one LDS buffer to 3
  peers (3 stores in flight per wave) gives the same per-CU egress as one store per load. Fewer
  pushing workgroups per byte is not reachable this way; balance units over ~48 workgroups instead
  (AG+GEMM 4 ranks: split=4, num_push=48 beat split=1, num_push=32 by 6% geomean).
- (2026-12-01) A running kernel can start SDMA copies: queue `hipStreamWaitValue64(copy_stream, ptr,
  target, GTE)` before the copies; the kernel raises `*ptr` (system-scope store or atomic). Works on
  plain hipMalloc / torch memory (the header's "hipMallocSignalMemory" requirement is not needed on
  tas-20261201), is resolved by the command processor ~1 µs after the store even with every CU held
  by 272 KB-LDS workgroups, and does not need a free CU. Make the data the copies read visible first
  (system-scope stores, `s_wait_storecnt 0` in every wave, barrier, then the counter bump). This
  replaces chunked launches (and their tails) with one launch for GEMM + RS over SDMA.
- (2026-12-01) GEMM + RS over SDMA: own tiles (which add the received partials) should wait for the
  copies' flags after their main loop, not before the tile: +4.4% geomean with 2 chunk launches. In a
  one-launch CU-driven RS (peer tiles storing straight to the peers) the same change is -0.9%.
- (2026-12-01) CU-driven RS on MI455X (peer tiles store their bf16 results into the peers' banks): the
  overhead over the same launch without remote stores (~200+ µs on 70b o_proj 32k, 384 MB sent per
  rank) tracks total egress time, not per-CU store rate; a TDM store epilogue (vs 16 B buffer stores)
  gives +0.5% (noise). Tiles of a wave finish together and all drain through the shared ~1.4 TB/s
  egress at once, each holding its CU.
- (2026-12-01) One-launch GEMM + RS over SDMA: dispatch the own tiles (which wait for received
  partials) chunk by chunk like the peer tiles, not over all own m-blocks. With GROUP_M spanning the
  chunks, every own wave mixes early-chunk tiles with last-chunk tiles; the latter hold their CUs on
  the flags (43..85 µs on 70b o_proj 16k) and the next own wave queues behind them. Chunk order:
  +2.5% geomean, -10% on 70b o_proj 16k. Per-tile `s_memrealtime` stamps (start, main-loop end, after
  wait, end) written to a debug buffer found this in one run; a GEMM-only launch next to independent
  copies was only ~3% slower, so copy contention was not the cause.
- (2026-12-01) A fully unrolled epilogue that loads, adds and stores one 16 B chunk per iteration
  (32 per thread for a 256x256 tile) runs as a chain of load latencies: the buffer store in between
  keeps LLVM from hoisting the next chunk's loads. Issuing the loads of 8 chunks first, then their
  adds and stores, took the 3-partial add epilogue from 19 to 9 µs per tile (GEMM + RS +3.9%
  geomean; batch 4 ~ 8 > 16). Copy side, RS over SDMA (distinct source per peer): ~1.19 TB/s egress
  max whatever the batch layout; ~12 µs fixed per data batch plus ~10 µs per flag batch.
  hipStreamWriteValue64 flags, flags folded into the next batch, or a separate flag stream are slower.
- (2026-12-01) Co-resident kernels on MI455X next to a 272 KB-LDS GEMM: a kernel on a second stream
  launched after the GEMM gets its workgroups dispatched only once the GEMM's whole grid has been
  dispatched; launched first, small workgroups (≤48 KB LDS, 128-256 threads, few VGPRs) sit next to the
  GEMM's at no cost. A CU-side mover (push kernel) co-resident with the GEMM is bounded by bytes in
  flight: ~4-5 GB/s per workgroup with 32 KB of LDS staging (TDM load-wait-store-wait), far from the
  ~1.4 TB/s egress; one push workgroup per CU (256) hung (GEMM workgroups could not fit next to it on
  some CUs). Gate the GEMM on the side kernel's start (start counter + hipStreamWaitValue64) or the
  GEMM's waiting tiles can starve it.
- (2026-12-01) AG + GEMM over SDMA: keep the GROUP_M super-tiles inside each arrival segment (own rows,
  then each chunk of all peers). When a chunk segment is not a multiple of GROUP_M (16k: 24 m-blocks
  per chunk), a global swizzle puts the next chunk's tiles in the same group, m-fastest: they take CUs
  and spin while the ready chunk's tiles queue (llama3-70b qkv 16k: 360 → 313 µs, equal to the GEMM
  alone). Leave the short tail group short: evenly sized 12-wide groups cost 3.5-4% on every big-N
  shape, an 8-wide tail ~1.5% on two. To tell late copies from late waits, record a timing event after
  each SDMA batch on the copy stream next to per-tile stamps: the longest waits belong to the first
  wave's tiles, which start before their chunk exists.
- (2026-12-01) AG + GEMM over SDMA: whether a tile order that avoids straddling chunks pays depends on
  how a chunk segment's GEMM compares with the chunk's copy, ~0.11 x n_blocks at 4 ranks (both scale
  with M and K). Under ~3 (N ≤ 8192) a group spanning two chunks waits; above it every chunk lands
  long before its tiles and the global GROUP_M order's L2 reuse wins (+1.4..1.8% on N ≥ 13824).
  More chunks do not fix a late first chunk on GEMM-bound shapes: with 4 chunks no tile waited, but
  tile bodies ran 8-12% slower next to copies spread over most of the GEMM. Polling flags at system
  scope with s_sleep 1 vs 64 between loads made no difference.
- (2026-12-01) MI455X, 4 ranks: a GPU's egress to its 3 peers caps at ~1.45 TB/s however it is driven:
  SDMA broadcast alone 1.17-1.37 TB/s, a CU TDM push with 48-64 workgroups 1.29-1.41, both at once on
  separate buffers 1.33-1.48. Splitting a push between copy engines and CUs adds no bandwidth. One
  CU pushes 27-34 GB/s, so the CU-time a CU-driven push costs is set by its bytes, not by num_push.
