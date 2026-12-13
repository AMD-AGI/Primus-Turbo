# Tips: zero_gemm / HIP (Zero* collective GEMMs, device-posted SDMA) / gfx950

- (2026-12-12) MI355X SDMA rates (4 ranks of 8, 24-56 MiB per peer, one COPY_LINEAR <= 4 MiB each): one
  engine copies ~59 GB/s locally and writes a peer at ~58 GB/s, but reads a peer (remote-read pull) at only
  ~43 GB/s. A second engine per peer does nothing for writes (link-bound) and speeds reads up 15%
  (two engines ~52 GB/s per link). Measure the comm alone before choosing push or pull: the gfx1250 finding
  (pull at link speed on MI455X) does not carry over. zero_gemm_a2a: pull on the link engine plus an even
  engine that is no peer's link engine (round 2 of zero_gemm_a2a_hip_gfx950_20261212: op -9.3%).
- (2026-12-12) Only even engines start from a kernel doorbell (ROCM-32598), and KFD gives each engine 8 user
  queues for every process on the GPU. When extra queues go to other engines, make sure they do not land on
  another peer's link engine: two peers' copies on one engine was 50% slower than one engine per peer.
- (2026-12-12) On MI355X a remote-read SDMA exchange beside a running GEMM slows both badly (exchange alone
  820 us, GEMM alone 970 us, together 1400 us), while a remote-write exchange beside the same GEMM costs
  almost nothing (987 us). Measure the exchange *with* the GEMM running, not only alone: pull (2 engines)
  won alone but lost fused. zero_gemm_a2a on gfx950 pushes into the receiver's bank and copies bank -> out
  locally; that second copy ends one chunk after the last piece lands, so it needs smaller chunks (8 per
  peer; 4 was 7% slower, 16 2% slower). Comm-bound shapes (GEMM < 1/3 of the exchange) still prefer pull
  by ~5%. Round 4 of zero_gemm_a2a_hip_gfx950_20261212: op -9.2% (70b / glm -16%).
- (2026-12-12) HipKittens CDNA4 shared->register loads are inline asm (ds_read*), the MFMAs are builtins with
  no memory operands: an `asm volatile("s_waitcnt lgkmcnt(0)")` between them does not keep the scheduler from
  issuing an MFMA before its operands land. Put `__builtin_amdgcn_sched_barrier(0)` on both sides of the wait.
  Symptom: random wrong tiles in a few register groups that change from run to run (looked like a split-K
  sync bug), or one accumulator group always garbage after an unrelated code change moved the schedule.
- (2026-12-12) TN (wgrad, dw = a^T b with a [K, M], b [K, N] token-major) on the HK CDNA4 primitives:
  st_bf<64, 128, st_16x32_s> halves loaded K-major, col_l rt_16x32_s register tiles (ds_read_b64_tr_b16),
  mma_AtB into rt_32x32_s accumulators (as HK's attention backward). A plain two-stage loop with one barrier
  per K step and the next 16-row slice's reads issued behind the current MFMAs reaches ~1150 TF (83% of
  hipBLASLt's TN) at 256 x 256 tiles. Split-K partials at system scope (buffer b128 with sc0|sc1) and a
  relaxed system atomic per tile are correct across XCDs and cheaper than an agent-scope acq_rel counter
  (its buffer_wbl2 per workgroup cost ~400 us on a 2560-workgroup launch); the last slice reads the
  partials 16 x 16 B per thread in flight, in slice order (deterministic).
- (2026-12-12, correction of the sched_barrier entry above) The random wrong wgrad tiles had a second, real
  cause: HipKittens' col_l shared->register load (shared_to_register.cuh) is one inline asm of two
  `ds_read_b64_tr_b16` with plain "=v" outputs, so the compiler may give the first read's destination the
  register that holds the second read's address (seen: `ds_read_b64_tr_b16 v[142:143], v142 ...` then
  `... v142 offset:...`); when the LDS queue delays the second read, it reads from a clobbered address
  (wrong data, even illegal addresses). Do not use that asm in a loop the compiler schedules: issue the
  reads through `__builtin_amdgcn_ds_read_tr16_b64_v4i16` (same HK address math), and the compiler also
  places the lgkmcnt waits and keeps the register sets apart. Pin read/MFMA order with sched_barrier(0)
  (reads of slice k + 1 ahead of slice k's MFMAs), else the scheduler sinks each read to its first use.
