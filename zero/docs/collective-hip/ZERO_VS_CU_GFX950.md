# Zero* vs CU 拷贝：gfx950 上各个融合 kernel 的性能对比

测于 2026-12-12，4 × MI355X（smci355-ccs-aus-m01-17 的 GPU 0–3），seq 32768，Ulysses 4 / TP4，同一个会话里先后跑完。

- **Zero\***：集合通信的数据只由 SDMA 引擎搬，SDMA 包由 GPU kernel 自己写进队列；GEMM 是 HIP（HipKittens CDNA4 tile）。代码：`optimize/zero_gemm_a2a_hip_gfx950_20261212` @ a390f688（gemm_a2a 已经过两轮优化，其余三个算子是移植后的版本）。
- **CU**：`primus_turbo.flydsl.fused_collective_gemm`，FlyDSL GEMM，数据由同一个 launch 里的计算单元搬（push / pull CU）。

## 怎么比

- CU 的四个 bench（`benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,gemm_a2a}.py`）里的每个 op，Zero\* 跑语义相同的调用（`zero/benchmark/bench_zero_vs_cu.py`）：
  - `ag_gemm fwd latent up-proj`（MLA）：q（K = cq）和 kv（K = ckv）两个 `zero_ag_gemm` 背靠背；CU 是一个 launch，gather 一次 `[q_latent | c_kv | k_pe]`，还写出 k / v 的布局。
  - `gemm_rs bwd dgrad`：`d_q_latent`、`d_kv_latent` 两个 `zero_gemm_rs` 背靠背；CU 还把 `k_pe` 按 head 求和。`+ wgrad`：Zero\* 之后再用 HIP GEMM 算 `d_w_q`、`d_w_kv`（CU 在同一个 launch 里用 split-K 算）。
  - `a2a_gemm fwd o_proj (+res)`：`zero_a2a_gemm`，不加 residual（CU 加 residual 并保留 gather 后的 O）。`bwd QKV (+dW)`：`zero_a2a_gemm` 之后用 HIP GEMM 算 `dW_qkv`。
  - `gemm_a2a fwd QKV`：`zero_gemm_a2a`。`bwd o_proj (+dW)`：`zero_gemm_a2a` 之后用 HIP GEMM 算 `dW_o`。
- 时间：µs，launch 排在 GPU sleep 之后，30 次取中位数，再取 4 个 rank 的最大值。Zero\* 进程设 `HSA_ENABLE_SDMA=0`，CU 进程不设。
- **overlap 率** η = (T_gemm + T_comm − T_fused) / min(T_gemm, T_comm)：1 表示较短的那部分完全藏住，0 表示串行，负数表示比串行还慢。GEMM 一律用我们自己的 HIP GEMM，不用 hipBLASLt：
  - Zero\*：T_gemm 是它自己融合 kernel 的 GEMM 部分（`parts="gemm"`：不等、不拷，其余照常），加上单独的 wgrad GEMM；T_comm 是只跑 SDMA 拷贝（`parts="comm"`）。
  - CU：CU kernel 没有只跑 GEMM / 只跑拷贝的模式，所以 T_gemm 用同样这些 GEMM 在 HIP GEMM（`zero_gemm`）上的时间，T_comm 用 RCCL 单独跑的时间（CU bench 的那一列）。这两个都是替身：CU 自己的 GEMM 或拷贝比替身快时，η 会大于 1（例如 gemm_rs + wgrad，CU 在 kernel 里用 split-K 算 wgrad，比我们的 HIP GEMM 快得多）。

## 结果
### ag_gemm — fwd latent up-proj

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v3 | 968.7 | 890.2 | 1.088 | 644.4 | 591.6 | 0.45 | 725.8 | 670.2 | 0.75 |
| kimi-k2 | 764.3 | 719.7 | 1.062 | 378.5 | 591.5 | 0.54 | 368.3 | 670.1 | 0.87 |
| **geomean** | 860.5 | 800.4 | 1.075 | | | 0.50 (mean) | | | 0.81 (mean) |

### gemm_rs — bwd dgrad

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v3 | 1122.7 | 941.8 | 1.192 | 727.5 | 610.3 | 0.35 | 643.9 | 719.6 | 0.65 |
| kimi-k2 | 899.6 | 740.6 | 1.215 | 427.7 | 611.5 | 0.33 | 332.9 | 716.8 | 0.93 |
| **geomean** | 1005.0 | 835.1 | 1.203 | | | 0.34 (mean) | | | 0.79 (mean) |

### gemm_rs — bwd dgrad + wgrad

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v3 | 2302.4 | 1496.9 | 1.538 | 1935.7 | 609.6 | 0.40 | 1839.4 | 718.9 | 1.48 |
| kimi-k2 | 2069.6 | 922.9 | 2.242 | 1604.3 | 611.4 | 0.24 | 1506.2 | 716.9 | 1.81 |
| **geomean** | 2182.9 | 1175.4 | 1.857 | | | 0.32 (mean) | | | 1.65 (mean) |

### a2a_gemm — fwd o_proj (+res)

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 353.8 | 383.9 | 0.922 | 229.2 | 316.9 | 0.84 | 198.5 | 376.3 | 0.96 |
| llama3.1-70b | 1055.9 | 1076.6 | 0.981 | 845.9 | 598.6 | 0.65 | 761.8 | 703.1 | 0.55 |
| qwen3-30b-a3b | 412.8 | 370.1 | 1.115 | 119.5 | 325.1 | 0.27 | 101.0 | 372.8 | 1.03 |
| qwen3-235b-a22b | 759.2 | 729.3 | 1.041 | 440.1 | 598.4 | 0.63 | 381.3 | 706.4 | 0.94 |
| glm-4.7 | 1302.3 | 1248.7 | 1.043 | 939.6 | 873.8 | 0.58 | 773.3 | 1038.4 | 0.73 |
| minimax-m2.5 | 579.2 | 555.8 | 1.042 | 309.5 | 462.3 | 0.62 | 239.9 | 537.9 | 0.93 |
| deepseek-v3 | 2122.6 | 1866.9 | 1.137 | 1822.5 | 1149.7 | 0.74 | 1449.6 | 1384.4 | 0.70 |
| **geomean** | 787.3 | 758.6 | 1.038 | | | 0.62 (mean) | | | 0.83 (mean) |

### a2a_gemm — bwd QKV (+dW)

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 934.7 | 750.9 | 1.245 | 657.3 | 465.2 | 0.40 | 635.9 | 540.2 | 0.79 |
| llama3.1-70b | 2252.4 | 2306.7 | 0.976 | 2060.9 | 736.4 | 0.74 | 1931.0 | 875.5 | 0.57 |
| qwen3-30b-a3b | 634.5 | 475.4 | 1.335 | 287.8 | 395.6 | 0.17 | 260.0 | 457.6 | 0.93 |
| qwen3-235b-a22b | 1376.4 | 1137.2 | 1.210 | 999.3 | 670.1 | 0.44 | 940.6 | 788.2 | 0.75 |
| glm-4.7 | 2386.6 | 2068.0 | 1.154 | 2015.2 | 1010.1 | 0.63 | 1837.1 | 1208.3 | 0.81 |
| minimax-m2.5 | 1065.0 | 873.0 | 1.220 | 722.6 | 600.8 | 0.43 | 640.0 | 705.7 | 0.74 |
| **geomean** | 1293.0 | 1091.5 | 1.185 | | | 0.47 (mean) | | | 0.76 (mean) |

### gemm_a2a — fwd QKV

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 647.3 | 594.7 | 1.089 | 304.5 | 519.3 | 0.58 | 294.0 | 538.3 | 0.81 |
| llama3.1-70b | 1124.7 | 1211.8 | 0.928 | 968.0 | 828.4 | 0.81 | 964.3 | 871.4 | 0.72 |
| qwen3-30b-a3b | 531.9 | 428.6 | 1.241 | 154.4 | 443.6 | 0.43 | 141.0 | 454.9 | 1.19 |
| qwen3-235b-a22b | 888.2 | 797.1 | 1.114 | 469.4 | 751.5 | 0.71 | 457.2 | 788.0 | 0.98 |
| glm-4.7 | 1351.2 | 1258.0 | 1.074 | 896.7 | 1136.3 | 0.76 | 840.7 | 1215.4 | 0.95 |
| minimax-m2.5 | 784.0 | 719.7 | 1.089 | 313.9 | 673.0 | 0.65 | 298.6 | 703.6 | 0.95 |
| **geomean** | 845.1 | 778.7 | 1.085 | | | 0.66 (mean) | | | 0.93 (mean) |

### gemm_a2a — bwd o_proj (+dW)

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 679.7 | 553.2 | 1.229 | 403.6 | 366.2 | 0.25 | 389.0 | 372.7 | 0.56 |
| llama3.1-70b | 1713.5 | 1763.6 | 0.972 | 1541.8 | 672.5 | 0.74 | 1541.2 | 703.8 | 0.68 |
| qwen3-30b-a3b | 581.7 | 382.1 | 1.522 | 261.2 | 367.0 | 0.18 | 229.9 | 374.2 | 0.97 |
| qwen3-235b-a22b | 1195.6 | 1057.7 | 1.130 | 786.9 | 673.2 | 0.39 | 787.1 | 704.3 | 0.62 |
| glm-4.7 | 1914.3 | 1631.7 | 1.173 | 1486.0 | 981.3 | 0.56 | 1481.6 | 1041.2 | 0.86 |
| minimax-m2.5 | 934.6 | 640.0 | 1.460 | 554.4 | 520.4 | 0.27 | 535.1 | 538.9 | 0.81 |
| deepseek-v3 | 3049.4 | 3144.3 | 0.970 | 2755.3 | 1290.7 | 0.77 | 2686.2 | 1381.3 | 0.67 |
| **geomean** | 1236.5 | 1037.6 | 1.192 | | | 0.45 (mean) | | | 0.74 (mean) |

### summary

| kernel | op | shapes | Zero fused geomean | CU fused geomean | Zero / CU | Zero eta (mean) | CU eta (mean) |
|---|---|---|---|---|---|---|---|
| ag_gemm | fwd latent up-proj | 2 | 860.5 | 800.4 | 1.075 | 0.50 | 0.81 |
| gemm_rs | bwd dgrad | 2 | 1005.0 | 835.1 | 1.203 | 0.34 | 0.79 |
| gemm_rs | bwd dgrad + wgrad | 2 | 2182.9 | 1175.4 | 1.857 | 0.32 | 1.65 |
| a2a_gemm | fwd o_proj (+res) | 7 | 787.3 | 758.6 | 1.038 | 0.62 | 0.83 |
| a2a_gemm | bwd QKV (+dW) | 6 | 1293.0 | 1091.5 | 1.185 | 0.47 | 0.76 |
| gemm_a2a | fwd QKV | 6 | 845.1 | 778.7 | 1.085 | 0.66 | 0.93 |
| gemm_a2a | bwd o_proj (+dW) | 7 | 1236.5 | 1037.6 | 1.192 | 0.45 | 0.74 |

all 32 (op, model) pairs: Zero / CU geomean 1.160, Zero faster on 6

### Zero AG + GEMM, TP4 (no CU version of these)

| layer | seq | M | N | K | fused | T_gemm (HIP) | T_comm (SDMA) | eta | RCCL ag | serial (RCCL + hipBLASLt) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b qkv | 16384 | 4096 | 2560 | 8192 | 1445.6 | 520.6 | 1118.2 | 0.37 | 1268.6 | 1770.7 |
| llama3-70b qkv | 32768 | 8192 | 2560 | 8192 | 2592.2 | 949.6 | 2213.7 | 0.60 | 2485.7 | 3441.4 |
| llama3-70b gate_up | 16384 | 4096 | 14336 | 8192 | 2708.8 | 2645.8 | 1118.7 | 0.94 | 1268.3 | 4131.6 |
| llama3-70b gate_up | 32768 | 8192 | 14336 | 8192 | 5350.2 | 5287.8 | 2213.8 | 0.97 | 2483.8 | 8321.4 |
| llama3-8b qkv | 16384 | 4096 | 1536 | 4096 | 656.7 | 164.6 | 570.3 | 0.48 | 650.2 | 806.6 |
| llama3-8b qkv | 32768 | 8192 | 1536 | 4096 | 1291.5 | 295.0 | 1117.9 | 0.41 | 1268.7 | 1568.0 |
| llama3-8b gate_up | 16384 | 4096 | 7168 | 4096 | 865.7 | 675.9 | 570.3 | 0.67 | 650.2 | 1395.7 |
| llama3-8b gate_up | 32768 | 8192 | 7168 | 4096 | 1684.4 | 1369.6 | 1118.1 | 0.72 | 1269.5 | 2736.0 |
| qwen2.5-32b gate_up | 16384 | 4096 | 13824 | 5120 | 1686.1 | 1666.4 | 707.3 | 0.97 | 806.0 | 2604.0 |
| qwen2.5-32b gate_up | 32768 | 8192 | 13824 | 5120 | 3202.3 | 3169.8 | 1391.8 | 0.98 | 1568.8 | 5163.3 |
| **geomean / mean eta** | | | | | 1802.8 | 1050.9 | 1093.9 | 0.71 | | 2590.4 |

### Zero RS + GEMM, TP4 (no CU version of these)

| layer | seq | M | N | K | fused | T_gemm (HIP) | T_comm (SDMA) | eta | RCCL rs | serial (RCCL + hipBLASLt) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b o_proj | 16384 | 4096 | 8192 | 2048 | 1385.3 | 579.0 | 1118.2 | 0.54 | 1359.8 | 1775.6 |
| llama3-70b o_proj | 32768 | 8192 | 8192 | 2048 | 2506.6 | 1106.4 | 2223.5 | 0.74 | 2611.4 | 3520.2 |
| llama3-70b down | 16384 | 4096 | 8192 | 7168 | 1766.1 | 1468.1 | 1117.5 | 0.73 | 1365.4 | 2674.0 |
| llama3-70b down | 32768 | 8192 | 8192 | 7168 | 2904.7 | 2826.6 | 2223.2 | 0.96 | 2610.0 | 5471.9 |
| llama3-8b o_proj | 16384 | 4096 | 4096 | 1024 | 711.1 | 160.6 | 569.8 | 0.12 | 692.7 | 817.6 |
| llama3-8b o_proj | 32768 | 8192 | 4096 | 1024 | 1303.0 | 387.6 | 1117.4 | 0.52 | 1363.1 | 1595.5 |
| llama3-8b down | 16384 | 4096 | 4096 | 3584 | 815.8 | 423.1 | 569.3 | 0.42 | 697.2 | 1046.5 |
| llama3-8b down | 32768 | 8192 | 4096 | 3584 | 1421.6 | 828.7 | 1128.0 | 0.65 | 1360.2 | 2037.8 |
| qwen2.5-32b down | 16384 | 4096 | 5120 | 6912 | 1131.8 | 868.9 | 706.7 | 0.63 | 875.9 | 1681.0 |
| qwen2.5-32b down | 32768 | 8192 | 5120 | 6912 | 1820.4 | 1727.7 | 1401.7 | 0.93 | 1677.2 | 3263.7 |
| **geomean / mean eta** | | | | | 1444.1 | 783.4 | 1096.0 | 0.62 | | 2062.9 |

## 看到的

- 32 个（op, model）对里，Zero\* 的时间是 CU 的 1.160 倍（geomean），6 个比 CU 快：5 个是 GEMM 重的 shape（llama3.1-70b 的四个 Ulysses op、deepseek-v3 bwd o_proj），另一个是 llama3.1-8b fwd o_proj。GEMM 越重，SDMA 不占计算单元的好处越明显。
- 差距最大的是带 wgrad 的 op（gemm_rs + wgrad 1.86 倍，bwd QKV / bwd o_proj + dW 1.19 倍）。原因有两个：Zero\* 的 wgrad 在 op 之后单独跑，不和拷贝重叠；而且 wgrad 的形状（K = 32768，只有 64–144 个 tile，对 256 个 CU）在我们的 HIP GEMM 上利用率很低（MLA 的两个 wgrad 一共 1209 µs），CU 版本用 split-K。下一步：wgrad 放进 op（在拷贝的尾巴上算），HIP GEMM 加 split-K。
- 不带 wgrad 的 op 里，Zero\* 的 η 比 CU 低（0.34–0.66 对 0.79–0.93）：
  - 第一批 piece 要等第一波 tile 全部算完才有数据（一个 tile 的时间，K = 4096 约 100 µs，K = 8192 约 190 µs），最后一块还有一段尾巴（gemm_a2a 的本地拷贝、RS 的相加）。
  - RS 的 GEMM 部分比纯 HIP GEMM 慢 13–28%（MLA 的 dq + dkv：deepseek-v3 727.5 对 643.9 µs，kimi-k2 427.7 对 332.9 µs；peer tile 用 system scope store 写 staging）。
  - MLA 的 AG / RS 是两个 Zero\* op 背靠背，各自有一次开头和收尾。
- comm-bound 的 shape（qwen3-30b-a3b、minimax-m2.5）CU 领先最多：CU 的拷贝比 RCCL 还快（qwen3-30b fwd QKV：CU fused 428.6 µs < RCCL 单独 454.9 µs），而 SDMA 写对端受链路限制（约 58 GB/s）。
- TP4 的 AG / RS 没有对应的 CU 版本（CU 版只有 MLA 接口），只列 Zero\* 自己：GEMM 远大于通信的 shape η 接近 1（llama3-70b / qwen2.5-32b 的 gate_up 0.94–0.98，seq 32768 的 llama3-70b / qwen2.5-32b down 0.93–0.96），其余 0.12–0.74。

## 复现

    # Zero*（HSA_ENABLE_SDMA=0）
    torchrun --nproc_per_node 4 zero/benchmark/bench_zero_vs_cu.py
    torchrun --nproc_per_node 4 benchmark/ops/training/bench_ag_gemm_gfx1250.py --op zero_hip --breakdown --json
    torchrun --nproc_per_node 4 benchmark/ops/training/bench_gemm_rs_gfx1250.py --op zero_hip --breakdown --json
    # CU（不设 HSA_ENABLE_SDMA）
    torchrun --nproc_per_node 4 benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,gemm_a2a}.py --json
