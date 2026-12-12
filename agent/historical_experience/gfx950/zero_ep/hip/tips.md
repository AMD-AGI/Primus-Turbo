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

## CU-time campaign after the f315ea83 merge (2026-12-12)

Rule: EP op latency must not increase in any config (EP8 T=8192 / 4096, EP4 T=8192, rank 0 at 1.23x
rows, rank 0 at 4.5x rows). Accepted: wait 16-wave blocks on 3/8 of the CUs, local copy on 1/4,
kProgressTail 3: every config 0..-1.3% faster, CU-ms -10..-14% (EP8 T=8192 707 -> 626).

- [measurement] bench_ep_ops' sum varies ~0.5% run to run and drifts up to 0.7% between batches a
  few minutes apart. Compare means of 3+ runs against a baseline measured in the same batch, and
  bracket candidates with the baseline before and after.
- [skew configs] In bench_ep_ops `--hot-bias 0.015` gives rank 0 ~4.5x the mean rows (the op
  bench's router saturates); ~1.23x is `--hot-bias 1e-4 --hot-experts 4`. bench_moe_ep's
  `--hot-bias 0.015` is 1.24x. At 4.5x combine_final takes ~9 ms of a ~30 ms layer.
- [wait CUs] Fewer wait CUs cost latency unless the waves stay many: 4-wave blocks on 96 / 64 CUs
  +3.1 / +3.7% (EP8 T=8192). 16-wave blocks: 64 CUs no slower at EP8 T=8192, 48 no slower at
  T=4096 but +1.25% at EP4, 64 +2.1% at 4.5x skew (with or without kProgressTail); 96 CUs no
  slower anywhere. A wave's 64 lanes take one token each per round and a round ends only when all
  of them landed: a last round that is nearly empty (16-wave blocks on 48 CUs, W = 768 for 57344
  tokens) is the worst case (+3.5%).
- [progress tail] FENCEs where the last quarter's steps left halve (kProgressTail 3, +3 FENCEs per
  queue) shorten the copy after the last progress word: 4.5x skew -2.1%, else unchanged.
- [local copy CUs] local_copy on 1/4 of the CUs: slower (46 -> 96 us) but the wait after it spins
  less: CU -4% (EP8 T=8192), latency unchanged. On 1/8, a rank with many rows of its own (4.5x)
  waits for it (+2%).
- [combine_final CUs] Every variant on fewer CUs (64 x 4 / 8 / 16 waves, 32 x 16) kept or lost
  kernel time and lost 0.9-4.4% op time; it keeps half the CUs in 4-wave blocks.
