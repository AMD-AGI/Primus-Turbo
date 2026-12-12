# Prompt：把 Zero* collective + GEMM 迁移到 MI355X（gfx950）

把下面整段发给在 **有 ≥4 张可用 MI355X（gfx950）的机器**上的 agent。

---

你在一台有 ≥4 张 MI355X（gfx950, CDNA4）的机器上，把 Primus-Turbo 在 gfx1250 上已经跑通的 **Zero\* collective + GEMM**（3 kernel：post → GEMM → join）迁移到 gfx950。

**Zero\* 的定义（硬约束）：collective 的数据只由 SDMA copy engine 搬运，而 SDMA 包由 GPU kernel 自己写进用户态 SDMA 队列并敲 doorbell。不允许 host 发起数据搬运（不许 `hipMemcpy*` / `hipMemcpyBatchAsync` / RCCL 搬 collective 数据），也不允许 CU 拷贝 collective 数据。** 做不到就停下来汇报，不要退回 host copy 或 CU copy。

**顺序硬性要求：先 SDMA poster 在 gfx950 上跑通 → 再单卡 GEMM tile → 再 4 卡正确性（完整套件）→ 再性能基线 → 最后才按 `.cursor/rules/iteration_rules.mdc` 做单变量优化。不要跳步，不要一轮改多处。**

## 0. gfx1250 上的现状（只读，作为移植源）

- 分支 `optimize/zero_gemm_hip_gfx1250_20261212`，tip `c6fb3117`（以 `git log` 为准）。从它切新分支：`feat/zero_collective_gemm_gfx950`。
- 设计文档：`zero/docs/collective-hip/DESIGN.md`；上一轮 prompt：`zero/docs/collective-hip/PROMPT_4GPU.md`（环境、冒烟、gpulock 用法照抄）。
- 4 个算子（Python：`primus_turbo/zero/collective_gemm.py`，全是通用 bf16 矩阵接口，`C = A @ B^T`）：

  | 算子 | 输入 → 输出 | 通信 |
  |---|---|---|
  | `zero_ag_gemm` | a `[M,K]` → `[R*M,N]` | 每片 push 到 peer bank + FENCE flag；peer tile 等 flag |
  | `zero_gemm_rs` | a `[R*M,K]` → `[M,N]` | peer 部分和写 staging、bump counter；SDMA `POLL ==` counter 后 push；own tile 等 flag 再加 |
  | `zero_a2a_gemm` | a `[R*M,K]` → `[M,N]`，b `[N,R*K]` | 每个 peer 的行块 push 到它的 bank；tile 的 K 从 own 段开始走，进入 peer 段前等 flag |
  | `zero_gemm_a2a` | a `[M,K]`，b `[R*N,K]` → `[R*M,N]` | peer 列写 staging + counter 门控 push；接收端另一组引擎 `POLL >=` flag 后把 bank 拷进 out |

- 协议要点（移植时保持不变）：
  - heap = `[6 × 2^15 int64 flags][bank0][bank1]`。call e 用 bank `e&1`，flag 写成 e，等待方等到 `>= e`。
  - piece (src, c) 的 flag 槽位是 `src*64 + c`。
  - region 分配：AG=0，RS=1，AG_HEAD=2，A2A_GEMM=3，GEMM_A2A=4。
  - counter 目标值由 host 记录；Poster 每个队列先等上一轮 post 完成，再写新包。
- 代码分层：
  - `zero/csrc/sdma/`：用户态队列（`sdma_queue.cuh`，SDMA 7.x 包格式），`sys_sync.cuh`（系统 scope 访存和等待）。
  - `zero/csrc/collective/`：`zero_collective_gfx1250.cu`（post/join kernel），`zero_gemm_gfx1250.cu`（各 op 的 launcher）。
  - `zero/csrc/gemm/`：
    - `tile_config.cuh`：`Operand` / `A2aOperand` / `RotatedOperand`，即 at/cols/wait/b_for 接口。
    - `schedule.cuh`：Ag/Rs/A2a/GemmA2a 四个 Schedule。
    - `epilogue_gfx1250.cuh`：Store / StageSignal / AddPartials / GemmA2a 四种 epilogue。
    - `mainloop_gfx1250.cuh`：HipKittens CDNA5 rung 12，TDM + WMMA，256×256×128。
  - `zero/csrc/pytorch/`：binding。
- 测试：
  - 单卡：`zero/tests/test_zero_gemm_gfx1250.py`、`test_zero_collective_poster.py`。
  - 多卡：`test_zero_collective_gemm_gfx1250.py`（`--quick`、`--share-gpu`、`--backend hip|flydsl|mixed`）、`test_zero_a2a_gemm_gfx1250.py`。
  - bench：`zero/benchmark/bench_zero_gemm_tile.py`。
- gfx1250 结果，仅供参照（TP4，10 个 shape 的 geomean，单位 µs）：AG fused 679 / RS fused 529（HIP），tile 2582 TFLOPS。a2a 两个算子刚完成，还没做性能。

## 1. 哪些能直接搬，哪些必须重写

**可直接复用（尽量不改，或做成架构无关）**

- Python 层：workspace、pusher、epoch、flag 布局、counter、`notify` / `pull`（gemm_a2a：发送方引擎只发信号，接收方引擎从对端 bank 直接拉到 out）。
- `Push` 结构和 post/join 的协议逻辑。
- Schedule（tile 顺序和等待逻辑）、Operand 的 K 段遍历逻辑。
- 测试的检查逻辑（改文件名和 arch 判断即可）。

**必须按 gfx950 重写或验证**

1. **SDMA 包格式**。gfx1250 用的是 SDMA 7.x（`sdma_v7_1_0_pkt_open.h`），带 CPV 和 cache-policy 位。
   - MI355X 是 SDMA 4.4.x：以 ROCr `BlitSdma`（gfx9 分支）和 Linux `sdma_v4_4_2_pkt_open.h` 为准，逐个核对 COPY_LINEAR、FENCE、POLL_REGMEM（func 字段：3 是 `==`，5 是 `>=`）、ATOMIC 的 header 和 dword 布局。
   - 核对 COPY_LINEAR 的 count 位宽（单包最大字节数，ROCr 的 max single copy size），据此改 `kMaxCopyBytes`。
   - 去掉 gfx12 专有的 CPV / npd 字段。
2. **队列创建**。
   - 确认 `hsaKmtCreateQueueExt(..., HSA_QUEUE_SDMA_BY_ENG_ID, ...)` 在 MI355X 的 KFD 上能用。
   - 引擎数从 node properties 读（`NumSdmaEngines`、`NumSdmaXgmiEngines`），**不要沿用 `% 16`**。接收端 poster 的 `first_engine` 也要按实际引擎数和 XGMI 引擎分布重新选。
   - 确认 ring 放在 VRAM（`hipDeviceMallocUncached`）时引擎能取指、wptr/doorbell 语义一致。如果 VRAM ring 不行，可以改用 fine-grained host 内存放 ring：包仍由 kernel 写，仍算 Zero\*。
3. **内存模型（最大风险）**。gfx950 每个 XCD 有自己的 L2，跨 XCD 不一致，而且 coarse-grained 显存上 L2 是 write-back。
   - **CU 写、SDMA 读**（RS / GEMM+a2a 的 staging）：bump counter 之前要保证数据真正写回内存。核对 `__hip_atomic_store(..., SYSTEM)` 在 gfx950 上生成的 ISA（sc0/sc1/nt 位），检查是否需要 `buffer_wbl2 sc1` 加 `s_waitcnt vmcnt(0)`。`sys_sync.cuh::wait_mem_all` 的非 gfx1250 分支目前只有 `s_waitcnt(0)`。
   - **SDMA 写、CU 读**（bank）：flag 用系统 scope load 读到之后，读 bank 前可能需要 `buffer_inv sc1`，或者对 bank 用系统 scope load。否则可能读到 epoch e-2 留在 L2 里的旧数据，也就是 gfx1250 review 里的 §4.2 风险：在 gfx1250 上没复现，在 gfx950 上很可能复现。
   - **必须用 poison bank 的测试证伪**：bank 填 NaN 模式、背靠背调用、R=2/3/4。
   - flag / done 的分配和 SDMA FENCE / POLL 的 cache 策略也要按 gfx9 的位重新确认。
4. **GEMM tile**。gfx1250 的 mainloop 依赖 TDM、WMMA 和 320 KB LDS，gfx950 上都没有（MFMA，160 KB LDS）。
   - 保留 Schedule / Epilogue / Operand 的接口，新写 `mainloop_gfx950.cuh` 和 `tile_config` 的 gfx950 版本。实现可以选：
     - HipKittens CDNA4 的 bf16 GEMM（上游原样拷贝到 `zero/csrc/hipkittens_cdna4/`，**不要改拷贝本身**，改动放在 `zero/csrc/gemm/`）；
     - 或者自己写 MFMA 版本。
   - Operand 接口（`at(k)`、`cols(k,K)`、`wait(k)`、`b_for`）要保留，a2a 的段遍历和等待依赖它。
   - 单卡 tile 先和 hipBLASLt 比，至少持平再进入多卡阶段。
   - FlyDSL backend（参照 `primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py`：FlyDSL GEMM 加同一个 pusher）可以作为第二个 backend，非必须。
5. **构建**。`setup.py` 目前只在 gfx1250 构建 `primus_turbo.zero._C`（`with_zero` 条件，`*_gfx1250.cu`）。加上 gfx950 的翻译单元（`*_gfx950.cu`）和条件，`zero/build.sh` 要支持 `GPU_ARCHS=gfx950`。**不要破坏 gfx1250 的构建和行为**：共享头文件的改动要保证 gfx1250 生成的代码不变；在 gfx950 机器上没法验证 gfx1250，所以把共享文件的改动列清楚，交给有 gfx1250 的人回归。

## 2. 和 gfx950 现有实现的关系

`primus_turbo/flydsl/fused_collective_gemm/` 顶层的 gfx950 算子都用 **CU 搬数据**，而且是模型专用接口：

- `ag_gemm` / `gemm_rs`：MLA latent（`xq`、`xkv`、`dn`、`dr`、`dv`）。
- `a2a_gemm` / `gemm_a2a`：Ulysses，q/k/v 分组、sbhd/bshd、residual、in-kernel wgrad。

对应的测试和 bench：

- 测试：`tests/pytorch/ops/test_{ag_gemm,gemm_rs,a2a_gemm,gemm_a2a}.py`
- bench：`benchmark/ops/training/bench_{ag_gemm,gemm_rs,a2a_gemm,gemm_a2a}.py`

迁移范围：

- **第一步只迁移 Zero\* 的 4 个通用算子**，接口与 gfx1250 一致。
- 性能对照包括两部分：
  - 用等价矩阵 shape 对比上面这些 CU 版本，在 bench 的 shape 列表里挑和 Zero\* 语义一致的；
  - 对比非融合基线（RCCL collective + hipBLASLt GEMM）。
- Ulysses / MLA 的专用适配（q/k/v 拆分、residual、wgrad）放在之后，需要的话单独提。

## 3. 环境硬性要求

1. 所有 Zero\* 进程必须设置 `HSA_ENABLE_SDMA=0`（ROCr 自己的 SDMA 会和用户态队列抢引擎）。但用 ROCr SDMA 的对照路径（`hipMemcpyBatchAsync` 那类）不能加这个变量，否则会退化成 blit kernel，和自旋的 tile 互相死锁。
2. 有 `gpulock` 就让所有 GPU 作业都走它；`timeout` 放在 `docker exec` 里面。不要动别人的进程。
3. 开工前先做 P2P 和 RCCL 冒烟（照抄 `PROMPT_4GPU.md`），**P2P 或 RCCL 不通就停**。
4. 镜像需要能编 gfx950 的 HIP，并带 `libhsakmt`（KFD thunk，queue 创建要用）。

## 4. 步骤和每步的通过标准

1. **SDMA poster bring-up**（单卡）：`test_zero_collective_poster.py` 的 gfx950 版本全部通过。覆盖 COPY 跨 64 MB 分片、FENCE flag、`POLL ==` counter 门控、`POLL >=` flag 门控、ring 回绕、stream join。然后在两卡之间把数据 push 到 peer heap，flag 正确，数据逐字节一致。
2. **GEMM tile**（单卡）：`test_zero_gemm` 的 gfx950 版本全部通过（plain、ag、rs、a2a 各 schedule，R=1）；tile bench 和 hipBLASLt 对比，给出 TFLOPS 表。
3. **4 卡正确性**：
   - ag/rs 跑 share-GPU、4 卡 quick、4 卡 full、3 卡 full、2 卡 full；
   - a2a 两个算子跑 4/3/2 卡；
   - 都带 poison bank 和背靠背调用。
   - **不要只凭 `--quick` 宣称正确。**
4. **性能基线**：
   - 4 个算子的 3 kernel 完整 op，拆成 fused / gemm-only / comm-only 三项（`parts=`）；
   - 对比非融合基线，以及等价 shape 下的 gfx950 CU 版本；
   - shape 取真实模型（Llama-70B、Qwen、DeepSeek 等，TP4 / Ulysses 4）。
5. 停下来汇报，等确认后再开优化轮。

## 5. 不要做的事

- 不要用 host 发起的拷贝或 CU 拷贝代替 SDMA（哪怕只是"临时"）。
- 不要改 `zero/csrc/hipkittens*/`（上游原样拷贝）。
- 不要在一轮里同时改 mainloop、epilogue 和调度。
- 不要把单卡 plain tile 的收益当成 3 kernel 训练 step 的收益。
- 不要改变 gfx1250 的行为。

## 6. 交付

- 分支 `feat/zero_collective_gemm_gfx950`：commit 加 push，commit message 写清楚验证了什么。
- 在 `zero/docs/collective-hip/DESIGN.md` 加 gfx950 一节：SDMA 4.4 包格式差异、内存模型处理（具体用了哪些 ISA）、引擎分配、tile 实现。
- 结果表：正确性矩阵、tile TFLOPS、4 个 op 的 fused/fgemm/fcomm 拆分与对照。
- 列出所有改过的共享文件，交给 gfx1250 回归。
