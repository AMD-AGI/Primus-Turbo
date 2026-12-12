# zero_ep HIP tips (gfx950)

What was measured on MI355X while porting ZeroEP (EP8, hidden 7168, 128 experts, top-8, T=8192 unless
noted); details in `zero/docs/ep-buffer/zero-ep-report-mi355x.html`. The knobs live in
`zero/csrc/ep/gfx950/tuning.cuh`; the per-peer queue count is `num_queues` in `primus_turbo/zero/ep.py`.

- [engines] One queue on the link's recommended engine moves 59.3 GB/s (60.1 with 4 MiB packets);
  2 / 4 queues on the same engine are slower (51.0 / 49.4 GB/s), 2 / 4 engines on one link barely
  faster (61.7 / 62.3): the link is the limit. Hence one queue per peer by default.
- [engines] A kernel's doorbell does not start a user queue on an odd engine (ROCM-32598, engine 13
  reproduces); any even engine reaches a peer at the same 59.3 GB/s. KFD gives each engine only 8
  user queues per GPU, ROCr's own included: run with `HSA_ENABLE_SDMA=0`.
- [ring padding] Never pad the ring with zero dwords: each is a NOP that costs the engine ~2 us.
- [progress FENCEs] A remote FENCE holds the engine 4-7 us. Progress FENCEs per queue 2 / 4 / 8 / 32:
  the four EP ops take 5322 / 5314 / 5387 / 5577 us per layer, so kProgressFences = 4.
- [combine post window] With one queue per peer a queue walks all 8192 tokens of its source, and
  every window costs a few serial round trips: kPostWin 64 -> 256 cut combine_kernel 1104 -> 404 us.
- [wait / final CUs] wait's expand and combine_final spin while rows land at link speed. CU caps
  256 / unlimited, 128 / 128, 64 / 64, 32 / 32: 5379 / 5274 / 5628 / 6076 us and 1178 / 704 / 492 /
  382 CU-ms per layer. Half the CUs (wait_expand_cus, final_cus) lose nothing; fewer lose time.
- [coherence] A CU's vector L1 keeps lines of uncached memory read with plain loads (199 / 200 reads
  stale after an engine rewrote them); system / device-scope (sc1) loads read fresh data (0 / 400).
  Everything the engines write is read through `EngineRows` / `load_engine` (sdma/gfx950/arch.cuh).
  The bug this caused: with 2000-byte rows, reading row P while row P + 1 (another engine) had not
  landed kept the shared line stale in L1.
- [coherence] A FENCE / ATOMIC never passes the COPYs before it (0 / 1100 stale reads), and two
  engines writing alternate rows that share cache lines lose no bytes (0 / 80).
- [DeepEP reference] Turbo DeepEP at 160 CUs memory-faults on EP8 (EP4 runs, no faster than 80 CUs).
  A faulting 8-rank job writes GPU core dumps of many GB into the working directory: run with
  `ulimit -c 0` and `HSA_ENABLE_COREDUMP=0`.
