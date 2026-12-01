# Performance trend

Primary metric: geomean over the 10 shapes of sum/fused (sum = hipBLASLt GEMM alone + RCCL default AG alone, measured in the same run). Secondary: geomean serial/fused. Forward-only op: Bwd columns are -.

| Round | Status | Description | geomean sum/fused | geomean serial/fused | min sum/fused | vs Baseline | Key Finding |
|-------|--------|-------------|-------------------|----------------------|---------------|-------------|-------------|
| 1 | BASELINE | SDMA hipMemcpyAsync per peer stream, 4 chunks + flag copies; FlyDSL nt_gemm_tile consumer in arrival order | 1.271 | 1.345 | 0.975 | — | Forward-only op. After unsynchronized back-to-back calls HIP puts every peer copy on SDMA engine 0x1 for the rest of the process (push 152 → 210-280 µs); this bench ran in that state |
| 2 | ACCEPTED | One stream of hipMemcpyBatchAsync: per chunk one SDMA broadcast to all peers + one broadcast of the flags | 1.428 | 1.517 | 0.970 | step +12.354%, fwd +12.354%, bwd — | fcomm -100..-120 µs on every shape; qkv +8..+53%; gate_up shapes GEMM-bound (FlyDSL tile 10-16% behind hipBLASLt) |

Correction (2026-12-01 17:58): rounds 1-2 timed the hipBLASLt GEMM on the uninitialized (zero) gathered buffer; on MI455X a GEMM over zeros draws less power and runs up to 25% faster (70b gate_up 32k: 2617 µs on zeros, 3281 µs on N(0, 0.02) data). The bench now fills the buffer with the real all-gather first (sum ≈ serial again). Round 2's code re-measured with the fixed bench, twice:

| Round | Status | Description | geomean sum/fused | geomean serial/fused | min sum/fused | vs Baseline | Key Finding |
|-------|--------|-------------|-------------------|----------------------|---------------|-------------|-------------|
| 2r | REBASELINE | Round 2 code, fixed bench (GEMM timed on gathered data), run 1 / run 2 | 1.538 / 1.528 | 1.527 / 1.513 | 1.185 / 1.188 | new baseline for rounds ≥ 3 | Every shape beats hipBLASLt + RCCL default; run-to-run noise ~0.7% |
| 3 | ACCEPTED | ag_gemm_sdma defaults issue_first=1, lds_cosched=auto (config only) | 1.561 | 1.552 | 1.192 | +1.5% vs 2r | Mid-size gate_up +2..5%; big gate_up power-capped (~0); run 2 had a host-skew period on 70b qkv (probe_stall medians normal) |
| 4 | ACCEPTED | ag_gemm_sdma default chunks=2 (was 4); bench --chunks follows the op default | 1.604 / 1.597 | 1.592 / 1.585 | 1.180 / 1.182 | +2.7% vs same-session c4 (1.557 / 1.558) | fcomm -38 µs on every shape (half the SDMA commands); 8b qkv 16k -17% fused; 70b qkv 16k +2.2% (trade-off, within 5%) |
| 5 | ACCEPTED | GROUP_M super-tiles inside each arrival segment (own rows, then each chunk) in ag_gemm_sdma | 1.626 / 1.625 | 1.605 / 1.610 | 1.193 / 1.196 | +1.0% vs same-session R4 control (1.617 / 1.601) | 70b qkv 16k -13% (fused = GEMM alone); big-N 16k gate_up +1.5% (8-wide tail groups); evenly sized 12-wide groups worse (-1.0%) |
| 6 | ACCEPTED | ag_gemm_sdma seg_swizzle=-1: per-segment GROUP_M only for N ≤ 8192 | 1.630 / 1.628 | 1.615 / 1.615 | 1.200 / 1.189 | +1.0% vs same-session R5 control (1.614 / 1.611); attributable ~+0.3% | Big-N 16k gate_up back to R4 GEMM time (-1.4%, -1.8%); chunks sweep under the new order keeps c2 (c4 1.555); spin s_sleep length irrelevant |
