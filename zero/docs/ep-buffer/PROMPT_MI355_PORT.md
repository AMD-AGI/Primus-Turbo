# 任务：把 ZeroEP 迁移到 MI355X（gfx950）

## 目标

ZeroEP 是 Primus-Turbo 里用 SDMA 引擎做 MoE expert-parallel dispatch / combine 的 HIP 实现，目前只在
MI455X（gfx1250）上跑。请把它迁移到 MI355X（gfx950），在 MI355X 上跑通单测，并和 Turbo DeepEP 在真实训练
用法下比较**延迟、显存和 CU 占用**。

- 代码基线：`AMD-AGI/Primus-Turbo` 分支 `feat/zero-ep-buffer-gfx1250` 的最新提交（至少包含 CU 优化的
  `c8d66b67`、`fe028ab3`）。在它上面新开分支，例如 `feat/zero-ep-gfx950`。
- 只写 HIP（ZeroEP 整体是 HIP 实现，不要改成 Triton / FlyDSL）。
- 只保留一份实现：gfx1250 和 gfx950 共用同一套 host 代码和 kernel 源码，架构差异收进小的 arch 层
  （packet 编码、engine 选择、wave 宽度、waitcnt / cache 指令）。不要复制出一份 `zero_ep_gfx950.cu`
  各自演化。gfx1250 的路径行为不能变；MI355 机器上如果编译不了 gfx1250，把改动用 `#if` 隔离好，并在交付时
  说明 gfx1250 需要在 MI455X 上复测。

## 先读这些

1. `zero/csrc/ep/zero_ep_gfx1250.cu` 文件头的注释：buffer（routing / staging / combine）、代际协议、
   dispatch（route + post）、wait（local copy + expand）、combine（reduce + post / final）、反向（replay）。
2. `zero/docs/ep-buffer/zero-ep-report.html`：设计、MI455X 上的性能和 CU 数据（用浏览器打开）。
3. `zero/csrc/sdma/sdma_queue.cuh`（gfx1250 的 SDMA packet 和建队列）、`zero/csrc/sdma/sys_sync.cuh`。
4. `primus_turbo/zero/ep.py`（`ZeroEPPool`、autograd）、`primus_turbo/zero/token_dispatcher.py`。
5. **gfx950 上 SDMA 的现成参考**：PR #805 part 2，commit `d040a5fe`
   "feat(deep_ep): SDMA engines move DeepEP v2 rows on gfx950 (opt-in)"（作者 Bo Yang）：
   - `csrc/pytorch/deep_ep/sdma_queue.cpp`：gfx950 上按链路选 engine、建 KFD 用户队列。
   - `primus_turbo/flydsl/deep_ep/sdma.py`：gfx950 和 gfx1250 两种 COPY_LINEAR / FENCE 编码的对照。
   - 它的提交说明里列了 MI355X 上踩过的坑，下面“已知差异”里摘了主要几条。

## 已知的 gfx1250 → gfx950 差异（必须逐条处理）

1. **SDMA packet 格式**：gfx1250 是 SDMA 7.x（ROCr `BlitSdmaV6`，`sdma_v7_1_0_pkt_open.h`），gfx950 是
   SDMA 4.4.x（Linux amdgpu 的 vega10 / sdma_v4_4_2 packet 头文件，ROCr 的 gfx9 blit）。
   - COPY_LINEAR：gfx1250 用 npd 位让 DW2 带 src/dst cache policy；gfx950 头就是 `op = 1`，DW2 为 0。
   - FENCE：gfx1250 带 L2 policy 和 cpv；gfx950 头是 `op = 5`，没有这些位。
   - ZeroEP 还用了 **ATOMIC（add64，到达计数）** 和 **POLL_REGMEM**，`d040a5fe` 里没有，要对照 SDMA 4.x 的
     头文件逐位核对，不要沿用 gfx1250 的 cache-policy 位。到达字每个 (source, queue) 只有一个写者，
     如果 ATOMIC 在 gfx950 上有问题，可以考虑改成 FENCE 直接写代数（注意 FENCE 只写 32 位，到达字现在是 64 位）。
   - 不要用 0 dword 做 padding：每个 0 dword 是一个 NOP，引擎要多花约 2 µs。ring 允许 packet 跨尾部回绕。
2. **engine 和队列（结构性改动，最大的一块）**：
   - gfx1250 上 KFD 对每条链路都推荐全部 16 个 engine，所以 ZeroEP 建 16 个队列（队列 i 在 engine i % 16），
     队列 i 从 `me + i` 开始轮流给**所有**接收方发包。
   - gfx950 上每条 xGMI 链路有自己推荐的 engine（`hsaKmtGetNodeIoLinkProperties` 的 `RecSdmaEngIdMask`），
     而且**只能用偶数号 engine**：kernel 写的 doorbell 启动不了奇数号 engine 上的用户队列（ROCM-32598，
     MI355X 每个奇数 xGMI engine 都复现）。
   - KFD 每个 engine 只给很少的用户队列（`NumSdmaQueuesPerEngine`，ROCr 自己的拷贝也占），要设
     `HSA_ENABLE_SDMA=0`，建队列失败时报清楚是哪个 engine 没有空闲队列。
   - 因此队列要**绑定到 peer**（每个 peer 1 个或几个队列，用该链路推荐的偶数 engine）。下面这些地方都依赖
     “任意队列能发给任意接收方、按固定顺序轮流”，要一起改，并且发送端和接收端保持一致：
     - post：queue i 取 expert e 的 slice `(i + e) % Q`，以及走接收方的顺序；
     - 到达字的布局 `[source][queue]` 和接收端 expand 里按“队列到达本 rank 的顺序”分组拷出（`queue_of`、
       `grp` 的计算），以及 `expands_early` 的边收边拷；
     - routing 元数据由哪个队列发（现在是 `(g - me) % NR % Q`）；
     - combine 的 post（每个队列负责一段来源 token，发完一个来源用 FENCE 写到达字）和 combine_final 的等待。
3. **wave64**：gfx950 是 wave64，gfx1250 是 wave32。`kWave`、`kWaves`、`kTokPerBlk`、`kRedParts` 等都会变。
   逐个检查 `__ballot`（gfx950 返回 64 位，代码里有 `(uint64_t)(uint32_t)__ballot(...) << (b0 & 63)` 这类按 32
   lane 写的掩码拼接）、`__shfl`、`laneid`、“lane j 负责 entry j”这类假设、按 wave 切分的循环步长。
   PR #805 里就出过 wave64 下 metadata slot 没填满的 bug（commit `968564d7`）。
   另外，MI455X 上的 CU 优化（`kWaitThreads = 512`，wait 的 expand block 和 local_copy 只占 5/8 的 CU）是按
   wave32 下“每个 CU 16 个 wave”调出来的：gfx950 上 512 线程只有 8 个 wave，block 大小和 CU 比例要在
   MI355X 上重新调（详见 `agent/historical_experience/gfx1250/zero_ep/hip/tips.md`）。
4. **HipKittens 依赖**：`zero_ep_gfx1250.cu` 用 `udna1/common/common.cuh` 里的 `kittens::laneid / warpid /
   WARP_THREADS`，这是 gfx1250 专用的，换成不依赖架构的小 helper。
5. **waitcnt / cache 指令**：kernel 里有 gfx12 语法的 `asm volatile("s_wait_storecnt 0x0")`，gfx950 对应
   `s_waitcnt vmcnt(0)`（gfx9 的 store 也计在 vmcnt 里）；`sys_sync.cuh` 的 `wait_mem_all` 已有 `#else` 分支可参考。
6. **一致性（重点验证，不能只看性能）**：MI355X 有 8 个 XCD，每个 XCD 一个 L2，SDMA 的写不会被 L2 snoop。
   - SDMA → CU：staging buffer 里的行是远端 SDMA 写进来的，wait 读之前要保证读到的是内存里的新数据
     （system-scope acquire 让 L2 失效，或者读走 uncached / glc 路径）。控制字和 combine 接收区现在就是
     uncached 分配的。
   - CU → SDMA：combine 的 partial 行、replay 的梯度行由 CU 写、SDMA 读；敲 doorbell 之前要把这些行从 L2
     写回内存（gfx9 上 system-scope release 会发 `buffer_wbl2`）。gfx1250 版本为了省开销用了 device-scope
     store 加 `s_wait_storecnt`，这个做法在 gfx950 上不一定成立，要单独验证。
7. **编译和 Python 侧的架构限制**：`zero/` 目前只为 gfx1250 编译（`setup.py` 里 `_gfx1250.cu` 后缀规则、
   `PRIMUS_TURBO_ZERO_ONLY`，`zero/build.sh` 写死 `GPU_ARCHS=gfx1250`）；`primus_turbo/zero/ep.py` 和
   `__init__.py` 里写着 “gfx1250 only”。都要放开 gfx950。
8. **拓扑**：MI355X 一个节点 8 卡，xGMI 全互联，`kMaxRanks = 8` 够用。测试里 8 卡的用例在 MI455X 4 卡机器上一直
   被跳过，迁移后要在 MI355X 上跑起来，同时也跑 4 卡。

## 建议步骤

1. 在 MI355X 上把当前分支原样编译通过（确定用哪个镜像 / 容器、ROCm 版本、能否同时编 gfx1250）。
2. 先做 arch 层：packet 编码、engine 选择、wave 宽度、waitcnt / cache 指令。写一个最小 SDMA 冒烟测试
   （两卡之间一个队列：COPY_LINEAR + FENCE + ATOMIC，kernel 写 wptr 和 doorbell），确认 packet 和队列都对。
3. 改队列模型（队列绑定 peer）以及依赖它的 post / expand / combine 逻辑。
4. 正确性：`zero/tests/test_zero_ep_dispatch.py`、`zero/tests/test_zero_ep_token_dispatcher.py`，4 卡和 8 卡都跑；
   再用 `zero/docs/ep-buffer/bench_moe_ep.py` 对比 ZeroEP 和 DeepEP 的输出校验和（`check` 两个数要完全一致）。
5. 性能，和 Turbo DeepEP 比（按 Primus 在 MI355X 上的实际配置：DeepEP 的 CU 数、sync-free stage 以 Primus
   的 MI355X 配置为准，另外各补一组 CU 更多的配置作为上限参考）：
   - op 级：`zero/docs/ep-buffer/bench_ep_ops.py`（dispatch、combine、combine bwd、dispatch bwd，µs/层）；
   - 端到端：`zero/docs/ep-buffer/bench_moe_ep.py`（完整训练 step 的时间、设备显存、torch peak）；
   - CU 占用：torch.profiler 抓 kernel trace，按 min(block 数, CU 数) × 时长统计每层 CU·ms（MI455X 上
     `rocprofv3` 在这个镜像里会崩，MI355X 上能用就用 rocprofv3）。
   - shape：EP8（也跑 EP4），hidden 7168，128 experts，top-8，group routing，每卡 T = 4096 / 8192，
     4 层和 8 层；再加一个负载倾斜的路由（给某个 rank 的 expert 加选择偏置，让它收到约 1.25 倍的平均行数）。
6. 输出一份和 `zero-ep-report.html` 结构相同的 MI355X 报告：设计改动、性能、显存、CU 占用，以及和 MI455X 的差异。

## 约束

- 跑 ZeroEP 时设 `HSA_ENABLE_SDMA=0`。
- docker 里的命令都加 `timeout`。
- 不要动别人的进程和容器。
- 不要改 bench 脚本的计时方式。
- commit / push 前先问我。

## 交付

- 迁移后的代码（新分支），gfx1250 路径保持不变或说明需要复测的地方。
- 4 卡、8 卡的单测结果。
- 性能、显存、CU 对比表（ZeroEP vs DeepEP），以及 MI355X 报告。
- 已知问题和没解决的风险（尤其是一致性和 engine / 队列数量的限制）。
