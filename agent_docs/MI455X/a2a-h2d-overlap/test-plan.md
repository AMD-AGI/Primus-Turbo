# MoE EP all2all 与 H2D/D2H 重叠：训练场景测试方案

目标：在真实训练的形状和下发顺序下，测出 EP all2all 与激活 offload 的 H2D/D2H 同时进行时，两边各被拖慢多少：

- all2all 在关键路径上，看它每次多花多少时间；
- 拷贝看保留了多少带宽。

脚本是 `benchmark/ops/training/bench_a2a_h2d_overlap.py`。它从同目录的 `config.py` 读取模型配置，单机 4 卡或 8 卡用 `torchrun` 运行。

## 1. 决定结果的两个因素

在 MI455X（gfx1250，ROCm 10.3，RCCL 2.32.3）上定位到，结果由下面两点决定，所以测试矩阵必须覆盖它们。

**all2all 走哪条实现。** 用 `NCCL_DEBUG_SUBSYS=COLL` 的 `AlltoAll impl selected` 确认：

| 通信器 | 单卡 all2all ≤ 256 MiB | > 256 MiB |
|---|---|---|
| WORLD | CE-Scratch（SDMA 引擎 0–2） | Direct（CU kernel） |
| `new_group`，`init_process_group` 不传 `device_id`（Megatron 的做法） | CE-Scratch | Direct |
| `new_group`，`init_process_group` 传了 `device_id`（从 WORLD split 出来） | Direct | Direct |
| `NCCL_CTA_POLICY_ZERO` 加注册窗口 | CE（SDMA） | CE |

256 MiB 是 RCCL 在 gfx1250 上 DDA fabric scratch 的默认大小，可以用 `RCCL_DDA_FABRIC_BUFFER_SIZE` 修改。

**主机下发顺序。** HIP 把 `hipMemcpyAsync` 的 H2D/D2H 派到 SDMA 引擎 0。ROCr 把拷贝对前序依赖的等待也写进引擎的命令环，因此同一个引擎上按主机下发顺序执行。先下发的拷贝会让后下发的 all2all 等到拷贝做完，即使 all2all 的数据早就准备好了。

Megatron 的细粒度激活 offload 正好是"拷贝先下发"：
- 模块结束时提交 D2H；
- backward 前提前提交 H2D reload；
- 这两种拷贝都在下一次 all2all 之前下发。

## 2. 指标

每个点分别测 all2all 单独跑、拷贝单独跑、两者同时跑三种情况。

| 指标 | 含义 |
|---|---|
| `a2a x` | 同时跑时 all2all 的耗时除以单独跑的耗时 |
| `a2a +us` | 同时跑时 all2all 多出的时间，即关键路径每次多付的时间 |
| `copy %` | 同时跑时的拷贝速率占单独跑时的比例 |
| `hidden` | (all2all 单独 + 拷贝单独 − 同时跑的总时长) / 两者中较短的一个，即较短一方被藏住的比例 |

折算到训练 step 的开销：把每个场景的 `a2a +us` 乘以层数和 micro-batch 数，再相加。

计时方法沿用训练场景方案：
- 各 rank 先 barrier 对齐，再用 GPU sleep 盖住主机下发开销，用 event 计时。
- 每个点取 15 次的中位数，跨 rank 取最大值。
- 拷贝用 pinned 内存和 `copy_(non_blocking=True)`，H2D、D2H 各一条 stream，与 Megatron 的 offload manager 相同。
- 进程绑到 GPU 所在的 NUMA 节点（`--host-numa local`）。

## 3. 测试步骤

以下命令都在 `benchmark/ops/training` 目录下执行。

### 阶段 0：环境和路径确认（必做，约 10 分钟）

1. **记录环境**：
   - GPU 型号和数量，ROCm、RCCL、torch 版本；
   - 训练框架里 `init_process_group` 是否传了 `device_id`，EP 组怎么建；
   - 所有 `RCCL_*`、`NCCL_*`、`HSA_*`、`GPU_*` 环境变量；
   - `numactl -H` 的输出，以及 GPU 的 NUMA 归属。
2. **查 all2all 的实现**：两种建组方式都跑一遍。

   ```bash
   for pg in unbound bound; do
     NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL torchrun --nproc_per_node 4 bench_a2a_h2d_overlap.py \
       --cases train --path-check --pg-init $pg 2>&1 | grep -a "== path\|\[0\] .*impl selected"
   done
   ```

3. **查拷贝用的 SDMA 引擎**（日志量大，只跑两次迭代）：

   ```bash
   AMD_LOG_LEVEL=3 torchrun --nproc_per_node 4 bench_a2a_h2d_overlap.py --cases micro --a2a-mb 64 \
     --copy-mb 16 --dirs h2d --comm world --orders copy --warmup 0 --iters 2 2>&1 | grep -a "Assigned SDMA engine" | head
   ```

4. **在真实训练里确认**：开 `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL` 跑 2–3 个 step，确认 EP all2all 的 `impl selected`。

### 阶段 1：基线和合成矩阵（约 10 分钟）

```bash
torchrun --nproc_per_node 4 bench_a2a_h2d_overlap.py --cases micro --pg-init unbound \
  --comm world,group,ce,d2d,gemm --orders copy,a2a --out micro.jsonl
```

- **维度**：all2all 32 / 128 / 256 MiB，拷贝 16 / 64 / 256 MiB，方向 H2D、D2H、双向，再乘以通信器和下发顺序。
- **两个对照组**：把 all2all 换成卡内拷贝（`d2d`，只有 HBM 流量）或 bf16 GEMM（`gemm`，只占算力）。如果这两组不受影响，就说明问题出在 SDMA 排队，而不是 HBM 或算力争用。

### 阶段 2：训练场景（核心，每种配置约 1 分钟）

场景按一层 MoE 来构造：
- 每卡每个 micro-batch 有 `--tokens` 个 token，EP 覆盖全部 rank；
- 按 Megatron 细粒度激活 offload 的时序（`--offload-modules`，默认 `core_attn,attn_proj,expert_fc1`）安排拷贝；
- all2all 字节数 = tokens × topk × hidden × 2，按均衡路由计算。

| 场景 | all2all | 同时进行的拷贝 |
|---|---|---|
| `fwd dispatch` | dispatch | D2H：dispatch 之前提交的 attention 侧模块（attn_norm、qkv_linear、core_attn、attn_proj、mlp_norm 中被选中的） |
| `fwd dispatch fp8` | FP8 dispatch（字节减半） | 同上 |
| `fwd combine` | combine | D2H：expert_fc1、moe_act |
| `bwd combine` | combine 的反向 | H2D：reload expert_fc1、moe_act |
| `bwd dispatch` | dispatch 的反向 | H2D：reload attention 侧模块 |
| `1f1b` | all2all | 一个 micro-batch 的 expert D2H，加另一个 micro-batch 的 expert H2D（EP all2all overlap） |

DeepSeek-V3 在 EP=4 下的大小如下（Kimi-K2 的 attention 侧减半）：

| tokens/卡 | all2all | attention 侧 offload | expert offload |
|---|---|---|---|
| 2048 | 224 MiB | 320 MiB | 224 MiB |
| 4096 | 448 MiB | 640 MiB | 448 MiB |

运行命令：

```bash
# 建组方式 × 通信器 × 下发顺序（--orders copy 是 Megatron 的顺序）
for pg in unbound bound; do
  torchrun --nproc_per_node 4 bench_a2a_h2d_overlap.py --cases train --pg-init $pg \
    --comm world,group,ce --orders copy,a2a --out train.jsonl
done
# 拷贝下发后到 all2all 就绪之间夹着的计算时间
for lead in 500 2000; do
  torchrun --nproc_per_node 4 bench_a2a_h2d_overlap.py --cases train --pg-init unbound \
    --comm group --orders copy --lead-us $lead --out train.jsonl
done
```

换成客户自己的配置时：
- **模型**：在 `config.py` 的 `MoEModelConfigs` 里加客户模型，需要的字段是 `hidden_size`、`num_topk`、`moe_intermediate_size`、`num_attention_heads`、`head_dim_qk`、`head_dim_v`，然后用 `--models` 指定。
- **`--tokens`**：取 seq × micro-batch / (TP × CP)。
- **`--offload-modules`**：与训练配置保持一致。
- **EP 大小**：等于 `--nproc_per_node`。

### 阶段 3：真实训练验证

用同一份训练配置跑以下三组，每组至少 30 个 step，取第 10–30 个 step 的 step time 中位数：

1. 关闭 offload；
2. 打开 offload；
3. 打开 offload，同时让 EP all2all 走 Direct，作为归因对照（例如设 `RCCL_DDA_ENABLE=0`）。

对 2、3 两组各抓 2–3 个 step 的 trace，可以用 `torch.profiler`，也可以用 `rocprofv3 --kernel-trace --memory-copy-trace`。如果 rocprofv3 的拷贝 trace 为空，就改用 `torch.profiler`。从 trace 里读：
- 每层 dispatch / combine 的耗时，与关闭 offload 时相比；
- all2all 开始时 offload 拷贝还剩多少没做完；
- 对照阶段 2 的 `a2a +us`，检查与预测是否一致。

### 阶段 4（可选）：8 卡和跨 tray

用 EP=8 重复阶段 2 的关键点，以及阶段 3：单机 `--nproc_per_node 8`，跨 tray 用 `--nnodes 2`。

## 4. MI455X 参考结果（单 tray，4 卡，EP=4）

数据位于 `data/train/`。下表是 DeepSeek-V3 在 Megatron 建组方式（`--pg-init unbound --comm group`）、拷贝先下发（`--lead-us 20`）时的结果：

| 场景 | T=2048（all2all 224 MiB，CE-Scratch） | T=4096（all2all 448 MiB，Direct） |
|---|---|---|
| `fwd dispatch` | all2all 225 µs，+4.0 ms（×18.8） | +3 µs（×1.01） |
| `fwd dispatch fp8` | +4.0 ms（×30）（112 MiB，CE-Scratch） | +8.0 ms（×37）（224 MiB，CE-Scratch） |
| `fwd combine` | +2.8 ms（×13） | +5 µs |
| `bwd combine` | +2.7 ms（×13） | +20 µs |
| `bwd dispatch` | +3.8 ms（×18） | +19 µs |
| `1f1b` | +4.0 ms（×19） | +11 µs |

其他配置的结果：
- **拷贝先下发、all2all 走 SDMA**：all2all 要等拷贝全部做完，`a2a +us` 为拷贝耗时的 0.96–1.03 倍，拷贝本身保留 97–100% 速率。注册窗口的 CE 路径（`ce`）在所有大小下都是这样。
- **`--lead-us 500`**：all2all 多出的时间变为"拷贝耗时 − 0.5 ms"，例如 4.04 ms 的拷贝对应 +3.53 ms。可见 all2all 等的是它就绪那一刻拷贝还剩下的部分。
- **all2all 先下发**：all2all 不超过 ×1.09（+≤14 µs），拷贝保留 94–100%。
- **all2all 走 Direct**（单卡 448 MiB，或 `--pg-init bound` 下的 `group`）：两种顺序都不超过 ×1.07（+≤22 µs），拷贝保留 97–100%。
- **对照组**（`micro`，拷贝先下发）：卡内拷贝和 GEMM 处在 all2all 的位置时，`a2a +us` 都 ≤ 7 µs。

按 DeepSeek-V3、T=2048、offload `core_attn,attn_proj,expert_fc1` 计算：如果拷贝紧挨着 all2all 下发，每层每个 micro-batch 的 4 次 all2all 合计最多多出约 13 ms。实际多出的时间要减去拷贝下发后、all2all 就绪前的那段计算时间。

## 5. 判定

- **重叠正常**：`a2a +us` 小于单独 all2all 的 5%，且 `copy %` ≥ 90%。
- **all2all 在 SDMA 引擎上排在拷贝后面**：拷贝先下发时 `a2a +us` ≈ 拷贝剩余时间，且 `impl selected` 为 CE-Scratch 或 CE。这正是本次定位到的情况。
- **拷贝排在 all2all 后面**：all2all 先下发时 `copy %` 偏低。这种情况的影响上限是一次 all2all 的耗时，拷贝越短，看起来越严重。

## 6. 需要客户提供

- 模型配置（hidden、topk、MoE intermediate、attention 头数和 head dim）、seq、micro-batch，以及 TP/CP/EP/PP；
- offload 的模块列表和 `--activation-offload-fraction`，是否开了 EP all2all overlap（`--overlap-moe-expert-parallel-comm`），是否用 DeepEP；
- 训练框架和版本，`init_process_group` 是否传 `device_id`；
- ROCm、RCCL、torch 版本和环境变量；
- 一组关闭 offload 时的 step time 基线。
