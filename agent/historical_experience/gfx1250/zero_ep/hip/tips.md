# zero_ep HIP tips (gfx1250)

- [CU-time, spinning kernels] wait_kernel's CU-time is blocks x (launch -> last remote arrival), not
  its copy work. Fusing an independent kernel (local_copy) into it made it start earlier and spin
  longer: T4096 CU-time +62% at unchanged latency. Reduce CU-time by holding fewer CUs while waiting
  or launching later, not by moving work into the spinning blocks. (campaign 20261212, round 2)
- [wait_kernel bandwidth] At T=8192 EP4 the wait expand copies ~1.9 GB per call at ~9 TB/s with 256
  blocks; capping at 128 blocks made it 8–12% slower (EP ops +2–3%). It is bytes-in-flight bound
  (one 14 KB row per wave, two load rounds), not spin bound. (round 3)
- [measurement] CU-time from torch.profiler over a few steps: drop the first profiled step and take
  the median over steps. With the mean of 10 steps one host hiccup (every rank's wait/final kernels
  spin through it) moved T=4096 from 150 to 213-277 CU-ms/layer with identical code. (round 4)
- [expand copy] Raising expand's in-flight loads per lane 16 → 32 (whole 14 KB row per round) made
  wait 6% slower: not load-round bound. (round 4)
- [wait CUs] 512-thread wait blocks (16 waves/CU) copy ~1.9x per CU vs 256-thread blocks: on half
  the CUs CU-time −16% with wait +5%. Size expand blocks by waves, not by CUs. (round 5)
- [wait CUs, accepted] 512-thread wait expand blocks on 5/8 of the CUs: ZeroEP CU-time −11.5% at
  +0.8% EP latency, e2e unchanged. wait is ~9 us slower at both 129 and 161 blocks, so that cost is
  not the copy rate. (round 6)
- [combine_final CUs] Do not fold combine_final onto fewer CUs: it runs 32 waves/CU of latency-bound
  uncached reads; 160 resident 16-wave blocks made it 23-60% slower. Folding works only where waves
  per CU are below occupancy (wait: 8). (round 7)
- [combine is SDMA-bound] A 15% faster combine reduce (occupancy 6 → 8) made combine_final 31% longer
  by the same time: the final spins on all CUs until the last partial lands. Combine CU-time only
  drops by shortening the final's spin (launch later / hold fewer CUs), not by a faster reduce. (round 9)
- [local_copy CUs, accepted] local_copy as 16-wave blocks on 5/8 of the CUs: −3.1% ZeroEP CU-time at
  unchanged latency; it is slower (38 → 49 us) but that time comes out of the following wait's spin.
  (round 10)
