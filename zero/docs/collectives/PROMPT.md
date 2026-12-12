# Prompt：独立的 Zero* collective（ZeroAllGather / ZeroReduceScatter / ZeroAll2All）

把下面整段发给在 **有 4 张可用 MI455X（gfx1250）的机器**上的 agent。

---

你在一台有 4 张 MI455X（gfx1250）的机器上，给 Primus-Turbo 的 Zero\* 系列加上**不带 GEMM 的独立 collective**：`zero_all_gather`、`zero_reduce_scatter`、`zero_all_to_all`（等长切分）。它们复用已经在 collective + GEMM 里跑通的 SDMA 基础设施，在训练里替换非融合位置的 RCCL 调用。

**Zero\* 的定义（硬约束）：collective 的数据只由 SDMA copy engine 搬运，SDMA 包由 GPU kernel 自己写进用户态 SDMA 队列并敲 doorbell。不允许 host 发起数据搬运（`hipMemcpy*`、`hipMemcpyBatchAsync`、RCCL 都不行），也不允许 CU 拷贝 collective 数据，包括本 rank 自己那一份（本地拷贝也走 SDMA）。** 唯一的例外是 reduce-scatter 的**加法**：SDMA 不会做 bf16 加法，所以由 CU kernel 做求和，但它只能读本卡内存（自己的输入和本卡 bank），不能跨卡 load/store。做不到就停下来汇报，不要退回 host copy 或 CU copy。

**顺序硬性要求：先接口和协议设计（写进 DESIGN）→ 单个 op 的 4 卡正确性（完整套件）→ 三个 op 混合背靠背正确性 → 性能基线（对 RCCL，含和 GEMM 并发）→ 停下来汇报。确认之后再按 `.cursor/rules/iteration_rules.mdc` 做单变量优化。不要跳步，不要一轮改多处。**

## 0. 现状（只读，作为基础）

- 分支 `feat/zero-collective-gemm-gfx1250`，tip `a45e1d2b`（以 `git log` 为准）。从它切新分支：`feat/zero-collectives-gfx1250`。
- 先读：`zero/docs/collective-hip/DESIGN.md`（heap、flag、epoch 协议，4 卡回归结果），`zero/docs/collective-hip/PROMPT_4GPU.md`（环境、冒烟、构建命令照抄）。
- 已有 4 个融合算子都在 `primus_turbo/zero/collective_gemm.py`：`zero_ag_gemm`、`zero_gemm_rs`、`zero_a2a_gemm`、`zero_gemm_a2a`。这次要做的就是它们去掉 GEMM 之后的通信部分，但输入输出是任意用户 tensor，没有 GEMM 的 tile 可以借来做门控或求和。
- 可直接复用的基础设施：
  - **C++ poster**（`zero/csrc/collective/zero_collective.h`、`zero_collective_gfx1250.cu`）：
    - 一次 `post` 发一个 `Push`：每个 peer `chunks` 片 COPY_LINEAR，每片后面跟一个 FENCE 把 epoch 写进 peer 的 flag。
    - 可选 POLL_REGMEM 门控：`poll_ge=false` 时等计数器 `==` 目标值，`poll_ge=true` 时等 flag `>=` epoch。
    - 可选 `blocks` 不均匀切片，可选 `per_link` 按需排序。
    - `post_pair` 把两个 poster 的 post 合进一次 launch；`join` 让 stream 等到本 poster 最近一次 post 的拷贝全部完成；`queue_state` 用来诊断。
    - 单片上限 `MAX_COPY_BYTES = 64 MiB`。queue i 跑在 engine `(first_engine + i) % 16` 上。
  - **Python**（`collective_gemm.py`）：
    - `ZeroWorkspace`：对称 heap = `[6 × 2^15 int64 flags][bank0][bank1]`。call e 用 bank `e & 1`。
    - `ZeroPusher`：每个 group 一份 epoch。
      - `push`：发送方把数据推到 peer 的 bank，并升起 flag `rank * 64 + c`。
      - `notify`：只升 flag，不带数据。
      - `pull`：接收方用自己的另一组引擎，POLL 到 flag 后从 peer 的 heap 拷到任意目标地址（`zero_gemm_a2a` 就是这样把数据直接拉进 `out` 的）。
      - `join`：等上面这些拷贝完成。
  - **同步原语**：`zero/csrc/sdma/sys_sync.cuh`（`load_sys`、`store_sys`、`atomic_add_sys`、`wait_mem_all`、`spin_until_ge`，后者带超时打印）。
  - **ZeroEP**（`zero/csrc/ep`、`primus_turbo/zero/ep.py`）用的是同一个 `sdma/sdma_queue.cuh`，可以参考它的接收端写法。
- flag region 当前分配：AG=0，RS=1，AG_HEAD=2，A2A_GEMM=3，GEMM_A2A=4，5 空闲。FlyDSL backend（`primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py`）import 并 assert 这些常量。**heap 布局必须在所有 op 和两个 backend 之间保持一致**：加 region 只能往后加，改 `NUM_FLAG_REGIONS` 要同步检查 FlyDSL 那边。
- 参考数字（4 卡 TP4，RCCL 和 Zero 同一 session，µs）：融合算子里 SDMA 单独通信的时间（`fcomm`）已经明显快于 RCCL。
  - AG：llama3-70b qkv，每 rank 64 MiB，16K：RCCL 210.6 / SDMA 146.6；32K：353.7 / 272.9。10 个 shape 的 geomean 是 202.9 / 145.7。
  - RS 的数据搬运：geomean 189.2 / 148.5。注意 RS 的 `fcomm` 不含求和，求和在 GEMM 的 epilogue 里做。
  - 独立 collective 至少应该在大消息上达到这个水平。

## 1. 接口（Python，`primus_turbo/zero/collectives.py`，从 `primus_turbo.zero` 导出）

```python
zero_all_gather(x, group, *, out=None, chunks=None, num_queues=8) -> Tensor      # x [M, ...] -> [R*M, ...]，rank-major
zero_reduce_scatter(x, group, *, out=None, chunks=None, num_queues=8) -> Tensor  # x [R*M, ...] -> 本 rank 的 [M, ...]，求和
zero_all_to_all(x, group, *, out=None, chunks=None, num_queues=8) -> Tensor      # x [R*M, ...]，第 d 块发给 rank d；out 第 src 块来自 rank src
```

- 语义与 `torch.distributed` 的 `all_gather_into_tensor`、`reduce_scatter_tensor`、`all_to_all_single`（等长切分）一致，按第 0 维切分，tensor 必须 contiguous。
- **stream 语义**：所有工作排在当前 stream 上。stream 往下走时 `out` 已经完整，`x` 可以复用。所有 rank 在同一个 group 上按相同顺序调用（和融合算子共用 epoch，可以混着调用）。
- dtype：AG 和 A2A 按字节搬运，任意 dtype。RS 支持 bf16 和 fp32，fp32 累加，按 src rank 0..R-1 的**固定顺序**求和，所以结果按位可复现，和到达顺序无关。
- 还要提供零拷贝快速路径：`zero_symmetric_empty(shape, dtype, group)` 从对称 heap 分配 buffer。`out`（AG、A2A）或 `x` 在 heap 里时，可以省掉一次中转拷贝。通用路径必须先做对，快速路径之后再加。
- CUDA graph：epoch 由 host 记录，graph replay 会复用同一个 epoch，flag 已经 `>=` 它，会读到旧数据。所以这次不支持 graph，capture 中调用必须直接报错，**不能静默出错**。

## 2. 设计要点（先写进 `zero/docs/collectives/DESIGN.md`，再写代码）

1. **AllGather**：
   - 本 rank 那一份用本地 SDMA 拷进 `out[rank]`。
   - 通用路径有两种候选，都是两跳，**两种都实现最小版本，用数据决定默认值**：
     - push：发送方把 `x` 推进 peer 的 bank 并升 flag，接收方的引擎 POLL flag 后把 bank 拷进 `out`；
     - pull：发送方先在本地把 `x` 拷进自己的 bank 再 notify，peer 从这个 bank 拉进自己的 `out`。
   - 快速路径：`out` 在 heap 里时，发送方直接写进 peer 的 `out`，一跳完成。
   - 接收端的完成也必须被 `join` 覆盖，也就是 stream 往下走时 peer 的数据已经落地。
2. **ReduceScatter**：
   - SDMA 把 `x` 的第 d 块推进 rank d 的 bank 的槽位 src，并升 flag `(src, c)`。
   - 一个 CU reduce kernel 按 chunk 等 flag，读 bank 时必须保证读到的是新数据（system scope load 或先 acquire / invalidate，见 PROMPT_4GPU §4.2），然后把自己那块和 R−1 个槽位按固定顺序相加，写进 `out`。
   - reduce kernel 占用的 CU 数是关键指标（Zero 的卖点就是不占 CU），必须记录。在不拖慢的前提下用尽量少的 workgroup。
3. **All2All**：
   - 本 rank 那一块走本地 SDMA。
   - 通用路径同 AG，push 和 pull 二选一，用数据决定；快速路径同 AG。
   - 只做等长切分。变长切分（MoE dispatch）是 ZeroEP 的范围，不在这次里。
4. **大消息**：
   - 单片超过 64 MiB 要拆片。
   - bank 按需增长，但 FSDP 级别的消息（几百 MiB 每 rank）会让两个 bank 变得很大。定一个 bank 上限，超过就按段循环（每段一个 call），或者要求走零拷贝路径。把取舍写进 DESIGN。
   - 每个 peer 的片在 `num_queues` 个队列和引擎之间的分布、`chunks` 的默认值，都要用数据定。
5. **bank 复用不变量**：现有协议靠「call e+2 开始时，所有 peer 都已经结束 call e」来复用 bank `e & 1`。接收端的 bank→out 拷贝和 RS 的 reduce 都必须在本 rank 的 call 结束（stream 越过 join）之前完成，这个不变量才成立。在 DESIGN 里写清楚证明。
6. **新 flag region**：AG、RS、A2A 各要一个，或者论证可以复用已有 region。注意第 0 节的布局约束。

## 3. 正确性（新文件 `zero/tests/test_zero_collectives_gfx1250.py`，torchrun）

- AG、A2A 和 RCCL 的结果**按位一致**。RS 和 fp64 参考值比较，给出容差；同一输入跑两次结果按位一致。
- 尺寸覆盖：
  - 很小的（每 rank 1 行、奇数字节）；
  - 不能被 `chunks` 整除的；
  - 单片超过 64 MiB 的；
  - 超过 bank 上限、触发分段的；
  - 1 GiB 级别的。
  - dtype 覆盖 bf16、fp32，AG 和 A2A 再加 uint8。
- **背靠背混合**：AG、RS、A2A、`zero_ag_gemm`、`zero_gemm_rs` 交替调用，中间不加 barrier，`chunks` 和 `num_queues` 也来回切换。R = 4、3、2。bank 用 poison 模式（NaN 字节）填充。快速路径和通用路径都要跑。
- 两个 rank 共用一张卡（`--share-gpu`）的模式也要过，这是卡内拷贝路径。
- 现有回归不能坏：`zero/tests/` 全部、`test_zero_collective_gemm_gfx1250.py` 的 share、quick、full × hip、flydsl、mixed、`test_zero_a2a_gemm_gfx1250.py` 的 n = 4、3、2。可以直接用 `agent/workspace/zero_a2a_gemm_hip_gfx1250_20261212/run_round.sh`，加 `REGRESS=1`。
- **不要只凭 `--quick` 或单一尺寸宣称正确。**

## 4. 性能基线（新文件 `benchmark/ops/training/bench_zero_collectives_gfx1250.py`）

- 每个 op 和 RCCL 在同一 session 里对比，报 µs、algbw、busbw，取各 rank 的最大值（中位数迭代，先用 barrier 对齐 rank）。
- 尺寸：每 rank 1 MiB 到 1 GiB 的扫描，加上真实训练形状：
  - TP4 sequence parallel 的激活 AG / RS：llama3-70b、qwen3 的 hidden，16K / 32K token；
  - FSDP 参数 AG 和梯度 RS 的 bucket 大小（25–500 MiB）；
  - Ulysses 4 的 qkv / attention 输出 a2a（`bench_a2a_gemm_gfx1250.py` 里的 shape）。
- **和计算并发（主要卖点）**：在另一条 stream 上同时跑一个 hipBLASLt GEMM（TP4 形状），分别报：
  - GEMM 被拖慢了多少；
  - 两者总时间；
  - 对比 RCCL 在同样并发下的这两项。
- RS 另外报 reduce kernel 用了多少 CU、跑了多久。
- 零拷贝路径和通用路径分开报。

## 5. 环境硬性要求

1. 容器 `rccl-test`，`docker exec` 进去跑。**不用 gpulock。** `timeout` 放在 `docker exec` 里面。不要动别人的进程。
2. 所有 Zero\* 进程必须设置 `HSA_ENABLE_SDMA=0`（ROCr 自己的 SDMA 会和用户态队列抢引擎）。
3. 开工前先做 P2P 和 RCCL 冒烟（照抄 `PROMPT_4GPU.md`），**P2P 或 RCCL 不通就停**。`rocminfo` 卡住（内核 D 状态）也算不通。
4. 只改 `zero/csrc` 时用 `zero/build.sh` 编译（几秒）。不要改 `zero/csrc/hipkittens/`（上游原样拷贝）。
5. 机器每个 session 之间有 1–2% 的漂移，A/B 对比必须在同一 session 内交替跑。

## 6. 步骤和每步的通过标准

1. **设计**：DESIGN.md 写好接口、每个 op 的包序列（发送端、接收端各发什么包，等什么）、flag region、bank 不变量、大消息策略。不需要等确认，直接进下一步。
2. **AllGather**：4 卡正确性全部通过，在大消息上给出 push 和 pull 的对比数据，定默认值。
3. **All2All**：同上。
4. **ReduceScatter**：正确性、确定性都通过，记录 reduce 用的 CU 数。
5. **混合**：第 3 节的背靠背混合用例和现有回归全部通过。
6. **基线**：第 4 节的完整表格。
7. **停下来汇报**，等确认后再加零拷贝快速路径（如果前面还没做）或开优化轮。优化轮的接受条件必须能在真实训练 step 上成立（iteration rules），不能只看单个 op 的 microbenchmark。

## 7. 不要做的事

- 不要用 host 发起的拷贝或 CU 拷贝代替 SDMA，哪怕只是「临时」，包括本 rank 自己那一份。
- 不要让 RS 的 reduce kernel 跨卡读写。
- 不要改动现有融合算子的协议、flag 下标或 heap 布局，除非同时改 FlyDSL backend 并跑完它的回归。
- 不要在 CUDA graph capture 里静默出错。
- 不要一轮里同时改多个变量。
- 不要跳过完整 4 卡套件只凭 `--quick` 宣称正确。

## 8. 交付

- 分支 `feat/zero-collectives-gfx1250`：commit 加 push，commit message 写清楚验证了什么。
- `zero/docs/collectives/DESIGN.md`：设计、包序列、bank 不变量、各个选择背后的数据。
- 结果表：
  - 正确性矩阵（op × 尺寸 × R × 路径）；
  - 对 RCCL 的延迟和带宽；
  - 和 GEMM 并发时的拖慢和总时间；
  - RS 的 CU 占用。
- 列出所有改过的共享文件（`zero_collective.h`、`collective_gemm.py`、`sys_sync.cuh` 等），以及对应跑过的回归。
