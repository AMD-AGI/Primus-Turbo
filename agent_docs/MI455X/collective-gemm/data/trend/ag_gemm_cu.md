# Performance trend

Primary metric: geomean over the 10 shapes of sum/fused (sum = hipBLASLt GEMM alone + RCCL default AG alone, measured in the same run). Secondary: geomean serial/fused. Forward-only op: Bwd columns are -.

| Round | Status | Description | geomean sum/fused | geomean serial/fused | min sum/fused | vs Baseline | Key Finding |
|-------|--------|-------------|-------------------|----------------------|---------------|-------------|-------------|
| 1 | BASELINE | ag_gemm_cu: 32 pushing workgroups in the GEMM launch, one 256-row piece per peer each, flag per (src, m-block) | 1.021 | 1.016 | 0.622 | — | Push ~210 GB/s; bandwidth linear in pushing workgroups (~8 GB/s per CU, 1.27 TB/s with 192); qkv shapes slower than RCCL; 70b gate_up 32k beats SDMA (3013 vs 3082 µs) |
| 2 | ACCEPTED | TDM push: each wave stages up to ~34 KB in LDS, TDM load then system-scope TDM store to the peer (num_push=32, split=1 unchanged) | 1.570 | 1.558 | 1.212 | +53.8% | One CU's VGPR remote copy is capped at ~8-13 GB/s; TDM gives ~38 GB/s per WG, egress saturates ~1.3-1.6 TB/s at ~48-64 WGs; all 10 shapes beat RCCL |
| 3 | ROLLED BACK | Broadcast push: one TDM load per op, a TDM store to every peer (default split=1, num_push=32 -> only 16 units on 16k shapes) | 1.415 | 1.405 | 1.233 | +38.6% | R2 control same session 1.576 (-10%); per-CU remote egress stays ~37 GB/s with 3 stores in flight; first run measured stale FlyDSL binaries (cache key misses nested-kernel helpers) |
| 4 | ACCEPTED | Push config split=4, num_push=48 (R2 kernel) | 1.673 | 1.656 | 1.216 | +63.9% | +6.1% vs R2 control; fcomm 16k 233 -> 155 µs; qkv shapes -12..19%; SDMA same session 1.600 |
