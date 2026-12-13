# Zero\* vs CU 拷贝：gfx950 上各个融合 kernel 的性能对比

测于 2026-12-13（首版 2026-12-12），4 × MI355X（smci355-ccs-aus-m01-17 的 GPU 0–3），seq 32768，Ulysses 4 / TP4，Zero\*、CU、TP 三组在同一个会话里先后跑完。

- **Zero\***：集合通信的数据只由 SDMA 引擎搬，SDMA 包由 GPU kernel 自己写进队列；GEMM 是 HIP（HipKittens CDNA4 tile），wgrad 是我们的 TN kernel。代码：`optimize/zero_gemm_a2a_hip_gfx950_20261212` @ 39294402。
- **CU**：`primus_turbo.flydsl.fused_collective_gemm`，FlyDSL GEMM，数据由同一个 launch 里的计算单元搬（push / pull CU）。

## 结论

32 个（op, model）对里，Zero\* 的时间是 CU 的 **0.997 倍**（geomean），**17 个比 CU 快**；首版是 1.160 倍、6 个。

| op | 首版（12-12） | 现在（12-13） |
|---|---|---|
| ag_gemm fwd latent up-proj（MLA） | 1.075 | **0.962** |
| gemm_rs bwd dgrad（MLA） | 1.203 | **0.958** |
| gemm_rs bwd dgrad + wgrad（MLA） | 1.857 | 1.007 |
| a2a_gemm fwd o_proj | 1.038 | **0.948** |
| a2a_gemm bwd QKV + dW | 1.185 | 1.085 |
| gemm_a2a fwd QKV | 1.085 | 1.040 |
| gemm_a2a bwd o_proj + dW | 1.192 | **0.957** |
| **32 对** | 1.160 | **0.997** |

Zero\* 的 GEMM 部分和 SDMA 部分如果完全重叠，它是 CU 的 0.885 倍：剩下的差距主要是重叠不完全（暴露时间），不是 GEMM 或拷贝本身慢（见“差距从哪来”）。这个对比只测单个 op；Zero\* 不用计算单元搬数据，训练里和别的 kernel 同时跑时的好处这里测不到。

## 怎么比

- CU 的四个 bench（`benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,gemm_a2a}.py`）里的每个 op，Zero\* 跑语义相同的调用（`zero/benchmark/bench_zero_vs_cu.py`）：
  - `ag_gemm fwd latent up-proj`（MLA）：`zero_ag_gemm_group`，q（K = cq）和 kv（K = ckv）一个 op：两个 gather 先发出，再两个 GEMM。CU 是一个 launch，gather 一次 `[q_latent | c_kv | k_pe]`，还写出 k / v 的布局。
  - `gemm_rs bwd dgrad`（MLA）：`zero_gemm_rs_group`，`d_q_latent`、`d_kv_latent` 一个 op。`+ wgrad`：`d_w_q`、`d_w_kv` 也在 op 里（peer tile 和 own tile 之间）。CU 还把 `k_pe` 按 head 求和，wgrad 在同一个 launch 里用 split-K。
  - `a2a_gemm fwd o_proj (+res)`：`zero_a2a_gemm`，不加 residual（CU 加 residual 并保留 gather 后的 O）。`bwd QKV (+dW)`：`dW_qkv` 和 GEMM 在同一个 launch 里。
  - `gemm_a2a fwd QKV`：`zero_gemm_a2a`。`bwd o_proj (+dW)`：`dW_o` 在 op 里，GEMM 之后。
- 时间：µs，launch 排在 GPU sleep 之后，30 次取中位数，再取 4 个 rank 的最大值。Zero\* 进程设 `HSA_ENABLE_SDMA=0`，CU 进程不设。
- **overlap 率** η = (T_gemm + T_comm − T_fused) / min(T_gemm, T_comm)：1 表示较短的那部分完全藏住，0 表示串行。GEMM 一律用我们自己的 HIP GEMM，不用 hipBLASLt：
  - Zero\*：T_gemm 是它自己 kernel 的 GEMM 部分（`parts="gemm"`：不等、不拷，wgrad 在内），T_comm 是只跑 SDMA 拷贝（`parts="comm"`）。
  - CU：CU kernel 没有只跑 GEMM / 只跑拷贝的模式，T_gemm 用同样这些 GEMM（和 wgrad）在 HIP GEMM 上的时间，T_comm 用 RCCL 单独跑的时间。这两个是替身：CU 自己的 GEMM 或拷贝比替身快时，η 会大于 1。

## 结果

### ag_gemm — fwd latent up-proj

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v3 | 826.1 | 882.4 | 0.936 | 733.5 | 582.6 | 0.84 | 736.3 | 668.0 | 0.78 |
| kimi-k2 | 708.4 | 716.2 | 0.989 | 372.1 | 580.7 | 0.66 | 371.9 | 668.0 | 0.87 |
| **geomean** | 765.0 | 794.9 | 0.962 | | | 0.75 (mean) | | | 0.83 (mean) |

### gemm_rs — bwd dgrad

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v3 | 868.9 | 952.9 | 0.912 | 700.5 | 601.2 | 0.72 | 644.3 | 719.6 | 0.64 |
| kimi-k2 | 751.6 | 746.0 | 1.007 | 385.2 | 601.2 | 0.61 | 334.3 | 716.9 | 0.91 |
| **geomean** | 808.1 | 843.2 | 0.958 | | | 0.66 (mean) | | | 0.78 (mean) |

### gemm_rs — bwd dgrad + wgrad

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| deepseek-v3 | 1584.9 | 1492.9 | 1.062 | 1554.4 | 604.5 | 0.95 | 1498.0 | 718.6 | 1.01 |
| kimi-k2 | 882.3 | 924.0 | 0.955 | 861.4 | 601.9 | 0.97 | 813.8 | 716.7 | 0.85 |
| **geomean** | 1182.5 | 1174.5 | 1.007 | | | 0.96 (mean) | | | 0.93 (mean) |

### a2a_gemm — fwd o_proj (+res)

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 351.4 | 383.7 | 0.916 | 227.9 | 313.8 | 0.84 | 199.3 | 369.3 | 0.93 |
| llama3.1-70b | 938.2 | 1089.0 | 0.862 | 877.3 | 617.3 | 0.90 | 757.7 | 701.1 | 0.53 |
| qwen3-30b-a3b | 352.3 | 372.7 | 0.945 | 118.7 | 316.9 | 0.70 | 101.1 | 373.4 | 1.01 |
| qwen3-235b-a22b | 681.7 | 726.4 | 0.938 | 441.0 | 606.4 | 0.83 | 381.4 | 706.0 | 0.95 |
| glm-4.7 | 1225.2 | 1252.6 | 0.978 | 974.5 | 925.1 | 0.73 | 768.9 | 1042.7 | 0.73 |
| minimax-m2.5 | 514.5 | 553.0 | 0.930 | 309.0 | 466.0 | 0.84 | 241.5 | 536.9 | 0.93 |
| deepseek-v3 | 2033.1 | 1887.9 | 1.077 | 1768.5 | 1201.1 | 0.78 | 1494.6 | 1381.4 | 0.72 |
| **geomean** | 721.2 | 761.1 | 0.948 | | | 0.80 (mean) | | | 0.83 (mean) |

### a2a_gemm — bwd QKV (+dW)

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 870.1 | 744.7 | 1.168 | 716.0 | 466.4 | 0.67 | 669.1 | 537.0 | 0.86 |
| llama3.1-70b | 2319.6 | 2297.4 | 1.010 | 2246.9 | 760.0 | 0.90 | 2113.2 | 875.1 | 0.79 |
| qwen3-30b-a3b | 580.8 | 476.0 | 1.220 | 349.5 | 386.4 | 0.44 | 291.6 | 458.1 | 0.94 |
| qwen3-235b-a22b | 1235.2 | 1134.6 | 1.089 | 1098.9 | 692.1 | 0.80 | 1035.8 | 788.3 | 0.87 |
| glm-4.7 | 2081.4 | 2055.2 | 1.013 | 2101.9 | 1066.2 | 1.02 | 1984.0 | 1210.2 | 0.94 |
| minimax-m2.5 | 890.0 | 867.3 | 1.026 | 687.3 | 606.9 | 0.67 | 696.3 | 704.6 | 0.77 |
| **geomean** | 1178.7 | 1086.7 | 1.085 | | | 0.75 (mean) | | | 0.86 (mean) |

### gemm_a2a — fwd QKV

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 600.3 | 588.8 | 1.019 | 351.0 | 523.8 | 0.78 | 294.1 | 543.6 | 0.85 |
| llama3.1-70b | 1112.0 | 1212.2 | 0.917 | 940.8 | 828.4 | 0.79 | 959.4 | 872.2 | 0.71 |
| qwen3-30b-a3b | 503.9 | 428.2 | 1.177 | 148.0 | 447.3 | 0.62 | 141.2 | 456.0 | 1.20 |
| qwen3-235b-a22b | 841.3 | 796.6 | 1.056 | 449.7 | 750.5 | 0.80 | 458.8 | 789.7 | 0.99 |
| glm-4.7 | 1345.4 | 1275.8 | 1.055 | 836.0 | 1136.5 | 0.75 | 839.2 | 1212.0 | 0.92 |
| minimax-m2.5 | 742.3 | 718.5 | 1.033 | 328.6 | 674.6 | 0.79 | 298.4 | 706.8 | 0.96 |
| **geomean** | 810.1 | 778.8 | 1.040 | | | 0.76 (mean) | | | 0.94 (mean) |

### gemm_a2a — bwd o_proj (+dW)

| model | Zero fused | CU fused | Zero / CU | Zero T_gemm | Zero T_comm (SDMA) | Zero eta | HIP GEMM | RCCL comm | CU eta |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 475.2 | 550.0 | 0.864 | 430.8 | 364.5 | 0.88 | 431.5 | 374.7 | 0.68 |
| llama3.1-70b | 1695.9 | 1779.6 | 0.953 | 1667.4 | 673.2 | 0.96 | 1675.4 | 703.5 | 0.85 |
| qwen3-30b-a3b | 427.9 | 378.8 | 1.129 | 282.2 | 366.2 | 0.78 | 250.4 | 374.1 | 0.98 |
| qwen3-235b-a22b | 864.0 | 949.7 | 0.910 | 849.6 | 672.8 | 0.98 | 851.9 | 705.6 | 0.86 |
| glm-4.7 | 1631.9 | 1645.6 | 0.992 | 1601.4 | 982.2 | 0.97 | 1595.9 | 1046.6 | 0.95 |
| minimax-m2.5 | 610.4 | 637.0 | 0.958 | 598.6 | 521.1 | 0.98 | 597.2 | 543.6 | 0.93 |
| deepseek-v3 | 2895.0 | 3159.0 | 0.916 | 2881.4 | 1289.4 | 0.99 | 3010.7 | 1382.2 | 0.89 |
| **geomean** | 978.6 | 1022.2 | 0.957 | | | 0.93 (mean) | | | 0.88 (mean) |

### summary

| kernel | op | shapes | Zero fused geomean | CU fused geomean | Zero / CU | Zero eta (mean) | CU eta (mean) |
|---|---|---|---|---|---|---|---|
| ag_gemm | fwd latent up-proj | 2 | 765.0 | 794.9 | 0.962 | 0.75 | 0.83 |
| gemm_rs | bwd dgrad | 2 | 808.1 | 843.2 | 0.958 | 0.66 | 0.78 |
| gemm_rs | bwd dgrad + wgrad | 2 | 1182.5 | 1174.5 | 1.007 | 0.96 | 0.93 |
| a2a_gemm | fwd o_proj (+res) | 7 | 721.2 | 761.1 | 0.948 | 0.80 | 0.83 |
| a2a_gemm | bwd QKV (+dW) | 6 | 1178.7 | 1086.7 | 1.085 | 0.75 | 0.86 |
| gemm_a2a | fwd QKV | 6 | 810.1 | 778.8 | 1.040 | 0.76 | 0.94 |
| gemm_a2a | bwd o_proj (+dW) | 7 | 978.6 | 1022.2 | 0.957 | 0.93 | 0.88 |

all 32 (op, model) pairs: Zero / CU geomean 0.997, Zero faster on 17

### Zero AG + GEMM, TP4 (no CU version of these)

| layer | seq | M | N | K | fused | T_gemm (HIP) | T_comm (SDMA) | eta | RCCL ag | serial (RCCL + hipBLASLt) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b qkv | 16384 | 4096 | 2560 | 8192 | 1449.5 | 524.5 | 1117.9 | 0.37 | 1267.3 | 1773.1 |
| llama3-70b qkv | 32768 | 8192 | 2560 | 8192 | 2595.0 | 955.1 | 2214.1 | 0.60 | 2488.3 | 3466.3 |
| llama3-70b gate_up | 16384 | 4096 | 14336 | 8192 | 2682.0 | 2644.5 | 1117.5 | 0.97 | 1268.3 | 4122.8 |
| llama3-70b gate_up | 32768 | 8192 | 14336 | 8192 | 5349.2 | 5299.9 | 2214.0 | 0.98 | 2485.6 | 8350.8 |
| llama3-8b qkv | 16384 | 4096 | 1536 | 4096 | 656.3 | 165.3 | 570.0 | 0.48 | 649.5 | 807.0 |
| llama3-8b qkv | 32768 | 8192 | 1536 | 4096 | 1293.3 | 296.1 | 1117.8 | 0.41 | 1267.3 | 1566.1 |
| llama3-8b gate_up | 16384 | 4096 | 7168 | 4096 | 863.7 | 676.9 | 569.8 | 0.67 | 650.0 | 1392.4 |
| llama3-8b gate_up | 32768 | 8192 | 7168 | 4096 | 1688.1 | 1354.2 | 1118.2 | 0.70 | 1267.1 | 2745.2 |
| qwen2.5-32b gate_up | 16384 | 4096 | 13824 | 5120 | 1681.3 | 1653.8 | 706.6 | 0.96 | 805.4 | 2587.4 |
| qwen2.5-32b gate_up | 32768 | 8192 | 13824 | 5120 | 3204.4 | 3186.6 | 1392.0 | 0.99 | 1569.2 | 5108.4 |
| **geomean / mean eta** | | | | | 1801.4 | 1052.0 | 1093.5 | 0.71 | | 2588.6 |

### Zero RS + GEMM, TP4 (no CU version of these)

| layer | seq | M | N | K | fused | T_gemm (HIP) | T_comm (SDMA) | eta | RCCL rs | serial (RCCL + hipBLASLt) |
|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b o_proj | 16384 | 4096 | 8192 | 2048 | 1321.2 | 486.3 | 1117.8 | 0.58 | 1365.2 | 1770.5 |
| llama3-70b o_proj | 32768 | 8192 | 8192 | 2048 | 2454.4 | 960.4 | 2224.0 | 0.76 | 2613.0 | 3519.3 |
| llama3-70b down | 16384 | 4096 | 8192 | 7168 | 1726.4 | 1385.7 | 1117.7 | 0.70 | 1364.0 | 2680.6 |
| llama3-70b down | 32768 | 8192 | 8192 | 7168 | 2824.0 | 2686.0 | 2224.1 | 0.94 | 2623.9 | 5489.2 |
| llama3-8b o_proj | 16384 | 4096 | 4096 | 1024 | 675.3 | 138.5 | 570.0 | 0.24 | 693.0 | 823.8 |
| llama3-8b o_proj | 32768 | 8192 | 4096 | 1024 | 1254.4 | 313.0 | 1117.9 | 0.56 | 1364.1 | 1596.1 |
| llama3-8b down | 16384 | 4096 | 4096 | 3584 | 779.1 | 377.5 | 570.2 | 0.45 | 695.1 | 1046.7 |
| llama3-8b down | 32768 | 8192 | 4096 | 3584 | 1379.4 | 755.0 | 1127.9 | 0.67 | 1364.3 | 2056.3 |
| qwen2.5-32b down | 16384 | 4096 | 5120 | 6912 | 1128.5 | 834.8 | 707.2 | 0.58 | 878.6 | 1680.9 |
| qwen2.5-32b down | 32768 | 8192 | 5120 | 6912 | 1804.3 | 1670.5 | 1402.6 | 0.90 | 1678.0 | 3269.2 |
| **geomean / mean eta** | | | | | 1401.8 | 704.1 | 1096.5 | 0.64 | | 2067.3 |

## 差距从哪来

每个 op 取各 shape 的 geomean（Zero\* 的各部分都是实测；“hipBLASLt”是同样的 GEMM 和 wgrad 在 hipBLASLt 上的时间）：

| op | Zero / CU | 完全重叠下限 / CU | 暴露时间 / CU | Zero GEMM 部分 / hipBLASLt | 纯 HIP GEMM / hipBLASLt | SDMA / RCCL |
|---|---|---|---|---|---|---|
| ag_gemm fwd latent up-proj | 0.962 | 0.821 | 0.142 | 0.866 | 0.868 | 0.871 |
| gemm_rs bwd dgrad | 0.958 | 0.770 | 0.189 | 1.029 | 0.919 | 0.837 |
| gemm_rs bwd dgrad + wgrad | 1.007 | 0.985 | 0.022 | 1.075 | 1.026 | 0.841 |
| a2a_gemm fwd o_proj | 0.948 | 0.837 | 0.112 | 1.133 | 0.950 | 0.866 |
| a2a_gemm bwd QKV + dW | 1.085 | 0.918 | 0.165 | 1.200 | 1.120 | 0.867 |
| gemm_a2a fwd QKV | 1.040 | 0.910 | 0.129 | 1.036 | 0.989 | 0.956 |
| gemm_a2a bwd o_proj + dW | 0.957 | 0.913 | 0.045 | 1.098 | 1.086 | 0.956 |
| **32 对** | 0.997 | 0.885 | | | | |

- 完全重叠下限 = max(Zero GEMM 部分, SDMA 部分)，暴露时间 = 融合时间减去它（都除以 CU 的时间）。下限在每个 op 上都低于 CU，所以剩下的差距主要是暴露时间。
- 拷贝本身不慢：SDMA 单独跑是 RCCL 的 0.84–0.96 倍。
- GEMM：前向和 dgrad 的纯 HIP GEMM 和 hipBLASLt 持平或更快（0.87–0.99）；带 wgrad 的 op 高一些，因为 TN wgrad 是 hipBLASLt 的 1.18–1.23 倍。融合 kernel 里的 GEMM 部分比纯 GEMM 慢：a2a 约 19%（按段走 K、等 piece），RS 约 12%（peer tile 以 system scope 写 staging，再加 own tile 的相加）。

## 从 1.160 到 0.997 做了什么

按时间顺序（提交都在 `optimize/zero_gemm_a2a_hip_gfx950_20261212`，括号里是做完后 32 对的 Zero / CU）：

1. **wgrad 进 op，TN wgrad 加 split-K**（86dbc036、fa2fa991；1.140）：MLA 的 wgrad K = 32768 而 tile 只有 64–144 个，没有 split-K 时 GPU 大半空着；gemm_rs 的 wgrad 夹在 peer tile 和 own tile 之间，藏在拷贝下面。
2. **staging 写和 partial 读批量化**（acad9261；1.123）：8 字节的 system-scope 原子写会把 epilogue 的循环串行化，改成 16 字节的 buffer 读写。
3. **a2a 的操作数地址每个 K step 只算一次**（979aa2f2；1.116）。
4. **AG / RS 分组 op**（5ccc3b0b、73de3b1c；1.100）：所谓“AG 干扰”其实是 post kernel 在等前一次 post 的拷贝做完；链式 post 只等调用开始前的那次。
5. **TN wgrad 换成 HipKittens 的 8-wave 调度**（756d9342、5001bbf0；1.056）：LDS 读改成每条一条指令的汇编（builtin 读会让编译器在每个 K step 前等 LDS DMA 的 `vmcnt(0)`，全局 load 完全没有重叠），主循环照搬 HipKittens bf16 NT kernel 的调度：wgrad 从 hipBLASLt 的 1.459 倍到 1.185 倍。
6. **a2a_gemm 的 wgrad 边收边算**（6ed6d259；1.037）：远端段的 wgrad tile 读每个 piece 之前等它的到达标志。
7. **RS 分组一次 launch 一个阶段**（d49a61ea；1.027）：两个 op 的 peer tile 拆成 4 次 launch，每次最后一波填不满 GPU，同样拆法的纯 GEMM 就慢 30%；合并后所有 op 的 peer tile 一次 launch、own tile 一次 launch。
8. **a2a stagger 的 chunk 数**（09499453；1.009）：gfx950 的 COPY_LINEAR 一次最多 4 MiB，原规则常因此放弃 stagger，各 peer 的最后一块在结尾一起到；改取块不超过 4 MiB 的最小 R − 1 倍数，7 个 shape 都是扫描里的最优。
9. **gemm_a2a 第一个 chunk 拆 K**（64405608；1.005）：一波 tile 一起算完，第一块要一个 tile 的时间才能发；第一个 chunk 的 tile 拆成两半 K，只在交换时间 ≥ 计算的 1.5 倍时用（拆分让 GEMM 多出约半个 tile 的时间）。
10. **a2a_gemm 的 GEMM 和 wgrad 一次 launch**（052731f2、da9572fd；0.993–0.997）：本地段 wgrad、GEMM、远端段 wgrad 原是三次 launch，每次等前一次跑完，且本地段只有 1/R 的 tile；现在是一个 kernel 里依次排的三类工作。

## 还剩什么

- **a2a_gemm bwd QKV + dW（1.085）**：暴露 0.165，最多在 qwen3-30b-a3b（1.22）和 llama3.1-8b（1.17）。远端段的 wgrad tile 要用到全部 token，通信结束后还要再跑一整个 tile 的时间。试过在同一个 launch 里对 wgrad 做 split-K：这两个 shape 快约 12%，其余 shape 和 split 慢 3–17%（fp32 partial 的流量和拷贝抢带宽），没有采用。
- **gemm_a2a fwd QKV（1.040）**：暴露 0.129，开头剩下的半个 tile 时间和最后一块的本地拷贝。
- **TN wgrad（hipBLASLt 的 1.185 倍）**：转置读 `ds_read_b64_tr_b16` 每个 lane 读 8 字节，实测约是 b128 读的一半速率；8-wave 的 128 × 64 wave tile 每个 K step 读 192 KB。hipBLASLt 在这个布局上用 4 个 128 × 128 的 wave，读量少三分之一。
- **融合 kernel 里的 GEMM 部分**：a2a 比纯 GEMM 慢约 19%，RS 慢约 12%。
- **通信主导的 shape**：qwen3-30b-a3b 上 CU 的拷贝比 RCCL 还快（fwd QKV：CU 融合 428 µs，RCCL 单独 456 µs），SDMA 写对端受链路限制（约 58 GB/s）。

## 复现

    # Zero*（HSA_ENABLE_SDMA=0）
    torchrun --nproc_per_node 4 zero/benchmark/bench_zero_vs_cu.py
    torchrun --nproc_per_node 4 benchmark/ops/training/bench_ag_gemm_gfx1250.py --op zero_hip --breakdown --json
    torchrun --nproc_per_node 4 benchmark/ops/training/bench_gemm_rs_gfx1250.py --op zero_hip --breakdown --json
    # CU（不设 HSA_ENABLE_SDMA）
    torchrun --nproc_per_node 4 benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,gemm_a2a}.py --json
