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
