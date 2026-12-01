# Performance trend

Primary metric: geomean over the 10 shapes of sum/fused (sum = hipBLASLt GEMM alone + RCCL default reduce_scatter_tensor alone, measured in the same run). Secondary: geomean serial/fused. Forward-only op: Bwd columns are -.

| Round | Status | Description | geomean sum/fused | geomean serial/fused | min sum/fused | vs Baseline | Key Finding |
|-------|--------|-------------|-------------------|----------------------|---------------|-------------|-------------|
| 1 | BASELINE | gemm_rs_cu: one launch, peer tiles store into the peer's bank (VGPR buffer stores, system scope) + per-tile flag, own tiles add partials | 1.241 | 1.256 | 1.119 | — | VGPR remote stores ~13 GB/s per CU stall peer tiles: fused − fgemm 100-215 µs on 70b; 8b o_proj ahead of SDMA (173 vs 211) |
| 2 | ROLLED BACK | TDM store epilogue: wave 0 stores the LDS-staged tile with one system-scope tensor store | 1.247 | 1.261 | 1.147 | +0.5% | Gain within noise (-3%..+1.5% per shape); fused − fgemm still ~235 µs on 70b o_proj 32k: a wave's tiles drain 384 MB through the shared ~1.4 TB/s egress together, so the per-CU store rate is not the limit |
| 3 | ROLLED BACK | Own tiles wait for their flags after the main loop (shared `c_add_wait` hook) | 1.235 | 1.252 | 1.124 | -0.5% | -0.9% vs same-session control 1.246 (70b o_proj 32k +3.8%); own tiles come last, little left to hide; the drain by peer tiles stays the overhead |
| 4 | ACCEPTED | Shared add epilogue issues partial reads in batches of 8 (gemm_rs_sdma round 7) | 1.243 | 1.258 | 1.122 | +0.2% | +0.2% vs control 1.241 (neutral); fgemm -20..-40 µs but fused is bound by the peer tiles' remote drain; kept as shared tile code |
| 5 | ROLLED BACK | Co-resident TDM push kernel on a side stream (peer tiles store locally + ready flag; push workgroups move tiles to the peers) | 0.952 | 0.960 | 0.749 | -23.3% | Correct but push-bound: LDS-limited bytes in flight (~4-5 GB/s per 32 KB workgroup); 128 workgroups 442 µs, 256 hang (GEMM cannot co-reside on every CU); a kernel launched behind the GEMM is dispatched only after the GEMM's grid |
