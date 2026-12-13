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
- (2026-12-13, correction of the entry above) Do not read LDS through the `ds_read_tr16_b64` builtin (or any
  LDS builtin) in a loop that also fills LDS with buffer loads straight into LDS (LDS DMA): the compiler cannot
  tell the reads from the DMA's destination and puts `s_waitcnt vmcnt(0)` before the first read after the
  loads, so the next step's loads are waited for right after issue and never overlap the MFMAs (find it in the
  ISA: a vmcnt(0) at the top of the K loop body). Issue each `ds_read_b64_tr_b16` as its own one-instruction
  asm (`"=v"` output, `"n"` offset: no address/result aliasing) and wait for the reads yourself
  (`s_waitcnt lgkmcnt(N)` + sched_barrier(0) before the MFMAs, and before a loop back edge, so the compiler
  never copies a register still in flight). TN wgrad: 1.440 -> 1.286 x hipBLASLt.
- (2026-12-13) The TN wgrad on HipKittens' 8-wave NT schedule (Mainloop::run as is, col_l reads, mma_AtB):
  1.286 -> 1.211 x hipBLASLt (12 shapes). What remains is LDS read rate: `ds_read_b64_tr_b16` moves 8 bytes
  per lane, ~138 B/clk per CU measured (half of the b128 reads the NT tile uses), and eight 128 x 64 waves
  read 192 KB per K step per CU (+64 KB of DMA writes) against 2048 MFMA clocks. hipBLASLt's kernel for this
  layout (MT256x256x64_MI16x16x1_MIWT8_8_WG32_8_1, DTLA1/DTLB1) uses four 128 x 128 waves: 128 KB of reads.
  Measured on the 8-wave kernel at the start: no MFMA -15%, no LDS reads -11%, no global loads -40%.
- (2026-12-13) Four 128 x 128 waves: 256 fp32 accumulators per lane. With rt_fl + MFMA builtins the compiler
  picks VGPR-form MFMAs and uses the AGPRs as spill slots (~400 v_accvgpr_mov/read/write per K step, 2.25 x
  hipBLASLt). Pinning the accumulators works: asm `v_mfma ... a[%2:%3], %0, %1, a[%2:%3]` with "n" register
  numbers, `asm volatile("" ::: "a255")` in the kernel so the descriptor allocates all AGPRs, s_nop before
  the first v_accvgpr_read. With a schedule of my own (reads interleaved one base tile per MFMA, one barrier
  per K step) it reached only 1.295 (the 8-wave plain loop then: 1.286): the global loads / barrier waits
  dominated with one wave per SIMD. Not yet tried: HipKittens' 4-wave schedule (MXFP8_4wave) on it.
- (2026-12-13) A kernel parameter captured by reference in a lambda (`[&]` using `p.split`) is copied to
  scratch, and every value read back from private memory counts as divergent: the K loop became an exec-mask
  loop, buffer resources were built in VALU and the loads became waterfall loops. Copy the fields to locals.
- (2026-12-13) K-major halves with 128-byte rows (16 x 64 bf16 blocks, a load fills 8 whole cache lines, as
  HipKittens' fp8 st_16x128_s) instead of st_16x32_s (16 half lines per load): no change (1.211 both).
- (2026-12-13) Overlapping a wgrad with an exchange it depends on: a GEMM tile of row chunk c needs piece c
  only, a wgrad tile (reducing over the tokens) needs every piece, and all peers' pieces arrive in parallel
  over the whole exchange. So the GEMM is the better consumer of arriving pieces: running the whole wgrad
  first (tiles waiting per piece) wins only when the exchange outlasts GEMM + wgrad (qwen3-30b-a3b -16%) and
  loses on the compute-bound shapes (+4..11%: its waves of waiting tiles hold the CUs). When compute-bound,
  run the own segment's wgrad first (no waiting; fills the GEMM's wait for the first piece), the GEMM, then
  the peers' segments. zero_a2a_gemm bwd QKV + dW: 1.268 -> 1.164 x CU.
- (2026-12-13) Several long-K GEMMs launched as row-range pieces (RS peer tiles, then own tiles, per op) pay
  one partial last wave per launch: MLA dgrads 576 + 192 + 192 + 64 tiles instead of 768 + 256 cost +30% on
  plain GEMMs. One launch over all ops' ranges (prefix sums over XCD-renumbered positions, per-problem
  fields picked with uniform selects, not an indexed kernel argument) removes it: RS GEMM part 1.485 ->
  1.124 x the plain GEMMs, gemm_rs dgrad + wgrad 1.146 -> 0.997 x CU.
- (2026-12-13) A spin wait that can call a function (sdma::spin_until_ge's report) inside a GEMM main loop
  turns the whole kernel into one with calls: 24 s_swappc, scratch, all 256 VGPRs, the loop split into
  blocks, -10..15% even when the wait is never taken. Keep in-loop waits inline (load_sys + s_sleep) and
  the fast path to one compare (the next piece's first K step).
- (2026-12-13) a2a_gemm stagger on gfx950: the rule "(R - 1) * waves pieces, else 8 unstaggered" gave up
  whenever those uneven pieces exceeded one COPY_LINEAR (4 MiB on gfx950, 64 MiB on gfx1250), which on gfx950
  is most shapes; unstaggered, every peer's last piece lands at the end and the last chunk's tiles still owe
  (R - 1) / R of their K. The smallest multiple of R - 1 (from (R - 1) * waves) whose pieces fit was the best
  of a 6..24 sweep on all seven Ulysses shapes: fwd o_proj 1.013 -> 0.944 x CU.
- (2026-12-13) Splitting only the first chunk's tiles over K (two halves) gets the first pushed piece out at
  half a tile time, but costs the GEMM ~half a tile time overall (those CUs run whole tiles half a tile
  later). Pays only when the exchange is well the longer (>= 1.5 x the op's compute incl. an in-op wgrad):
  gemm_a2a fwd QKV -1.6..-4.5% on four shapes, +0.5..+3.9% where compute-bound.
- (2026-12-13) A GEMM and a wgrad that depend on the same exchange: put them in ONE launch (work items in
  the order own-segment wgrad, GEMM tiles, peers' wgrad; the waits inside the kernel). Three launches each
  waited for the one before to drain and left a partial wave each (own segment = 1/R of the tiles): a2a bwd
  QKV + dW 1.153 -> 1.092 x CU. In one launch, putting waiting work (the peers' wgrad tiles) early holds CUs
  the GEMM needs: own-first beat all-first by 1..33%. Splitting the wgrad over K in that launch helped two
  shapes by ~12% and hurt the rest (fp32 partial traffic): shape-specific, not adopted.
