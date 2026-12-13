# 07 · 应用场景推演

三个场景按 spec 的 6 个问题逐一回答：现状、新 Runtime 怎么支持、可复用的代码、留在算子层的逻辑、额外开销、能否降低 GEMM 侵入性。三者**不使用同一种调度策略**：

| 场景 | 执行形态 |
| --- | --- |
| ZeroEP | 动态投递：设备侧根据路由生成包 |
| Collective GEMM | 静态计划：按形状构建一次，每次启动复用 |
| ZeroMoE | 混合：路由完成后在设备侧生成"带等待的动态计划" |

现状的细节见 [02](02-current-runtime-audit.md)，Runtime 的接口见 [06](06-proposed-runtime.md)。

## Scenario A · ZeroEP

**1. 现状**

- dispatch kernel 的 route 块交换各 rank 的计数，post 块（每队列一个 256 线程块）为每行或每个连续段写 COPY，再写元数据 COPY 和到达字的 ATOMIC，然后自己敲 doorbell（`ep/gfx1250/post.cuh` 中 2 个位点）。
- wait 阶段先做一次主机同步（`int(offs[-1])`，用于分配输出），然后 `local_copy_kernel` 和 `wait_kernel` 在整个传输期间忙等，最多占 5/8 的 CU。
- combine：同一个 grid 里，reduce 块写 partial 后打 tag，post 块自旋等 tag 再投递（3 个 doorbell 位点）；final 块自旋等到达。
- 队列通过 `queue_pool("zero_ep", …)` 获取，键里没有进程组，所有 EP pool 共享 16 个队列，靠"同一 stream"的未强制约定避免冲突。

**2. 新 Runtime 怎么支持**

- 每个 `(device, group, stream)` 一个 EP context，lease 8 个发送类队列（引擎 0..7；没有任何等待类队列存在时可以借 16 个，见 06 §3.2 的 E12 规则），`may_block = 0`。EP 的包在投递时数据已经就绪，不需要预投递等待。
- post 块改用 `reserve → emit → commit`，EP 在 gfx1250 路径上的 5 个位点（`post.cuh` 2 个、两种架构共用的 `combine.cuh` 3 个）收敛为一个 commit。
- 到达字改为 Runtime 的 Signal（ATOMIC 带 CPV，每个 signal 独占 cache line）。
- ring 空间沿用 rptr 约定（EP 现在就是这种），不再需要第二套。
- 不规则大小、多 peer：
  - 带宽是整卡共享的，所以"按目的 rank 分队列"对带宽没有意义；
  - 分队列的目的是包速率和 FIFO 独立。连续行合并成段可以把包数降一个数量级。
- expert 不均衡：热点 rank 收到更多字节，入卡上限 ~1.65 TB/s，由多个源分享【实验 E06】。Runtime 不做均衡，这是路由和容量策略的问题。

**3. 可复用**

路由、计数交换、slot/generation、展开（expand）kernel、行段合并逻辑全部保留。`post.cuh` 的包循环改为调用 L0 编码器和 L1 writer。

**4. 必须留在算子层**

- 路由与计数交换；
- 偏移计算；
- slot/generation 协议；
- 溢出检测与扩容；
- combine 的加权 reduce；
- 输出分配需要的主机同步。最后这一项是 torch 输出形状的要求，Runtime 无法消除，只能由算子改为按容量预分配。

**5. 额外开销**

- 热路径上没有：writer 是内联的，指令数与现在的手写序列相当，lease 在 pool 构造时取得。
- 多个 EP pool 共享一个 context 时，仍然要求它们在同一 stream 上，但这一点现在由 context 绑定 stream 来保证，不再是隐含约定。

**6. GEMM 集成**

EP 本身不与 GEMM 融合；与 grouped GEMM 的衔接见 Scenario C。

**降低 CU 占用的可选方向（研究项，不是 Runtime 本身的功能）**

`wait_kernel` 的忙等是 EP 现在最大的 CU 成本。对端 rank 在计数交换后已经知道每段在接收端的偏移，所以 SDMA 原则上可以直接写到最终布局，只在消费侧等一个 signal，而不必让 CU 在整个传输期间轮询（见 [08](08-research-opportunities.md) 候选 6）。

## Scenario B · Collective GEMM（AG-GEMM、GEMM-RS、A2A-GEMM、GEMM-A2A）

**1. 现状**

- `ZeroPusher.push` → `post_kernel`：为每个 (peer, chunk) 写 `[POLL] → COPY → FENCE(flag)`，末尾写 done FENCE，然后敲 doorbell。
- GEMM 侧有两个钩子，mainloop 没有改动：
  - `Schedule::wait`：AG 和 A2A 的对端 tile 在主循环或 K 段前自旋等 flag；
  - epilogue：GEMM-RS 的对端 tile 写 stage 后加 tile 计数，本 tile 在 epilogue 等对端 partial。
- `join_kernel` 自旋等 done。

已知问题：

- GEMM-RS 用相等比较 POLL 主机算出的目标；
- AG-GEMM 和 A2A-GEMM 消费侧在自旋后没有 acquire 就发 TDM load；
- GEMM-RS 每次调用分配 stage，而 SDMA 异步读它；
- GEMM-A2A 使用 send/recv 两组 Poster。

**2. 新 Runtime 怎么支持**

- 一个 collective context。队列按 [06](06-proposed-runtime.md) §3.2 的类分配：AG-GEMM、A2A-GEMM 的队列里没有等待，属于发送类（S，引擎 0..7）；GEMM-RS 和 GEMM-A2A 的队列预投递了等待，属于等待类（W，引擎 8..15）。两类不能共用引擎（E12）。每个算子按形状键缓存一个静态计划。
- 条目的写法：

| 算子 | 等待 | 拷贝 | 通知 |
| --- | --- | --- | --- |
| AG-GEMM | 无（本 rank 输入在启动时就绪） | 本地 `a` 的 chunk → 对端 bank | 对端本地 flag（读端） |
| GEMM-RS | tile 计数 `≥ epoch_base + tiles_per_chunk`（设备侧 target） | stage chunk → 对端 bank | 对端 flag |
| A2A-GEMM | 无 | 不均匀 `blocks` 段，`order_rot` | 对端 flag |
| GEMM-A2A | 对端：本地计数 → notify；接收端：本地 flag → 从对端 bank 拉取 | 两个序列放在同一 context 的不同队列上（同一 lease 即可，不再需要两组 Poster） | — |

- GEMM 侧改两处：
  - `Schedule::wait` 改为调用 `zero_rt::wait_acquire(sig, target)`，补上 acquire（修复 AG/A2A-GEMM 的隐患，E15 验证）；
  - epilogue 的计数改为调用 `signal_release`。
- join 改为 `ctx.wait(stream, plan.done)`。只在需要完成信号的地方发 signal，不再每次投递都写 done FENCE。
- stage 的生命周期：`ctx.retain(stage, until=plan.done)`。stage 仍由 torch 分配，只是不会在 SDMA 读完之前被复用。

**3. 可复用**

- 4 个 schedule 和 epilogue；
- chunk 几何；
- tile 顺序和 `seg_swizzle`；
- Push 的分配策略（`per_link`、`blocks`、`order_rot`），作为 Policy；
- GEMM tile 本身：不修改 mainloop，满足"不修改现有 GEMM kernel"的约束。

**4. 必须留在算子层**

- tile 顺序与 chunk 划分（它决定了预投递序列的就绪顺序）；
- bank 布局；
- RS 本 tile 对 partial 的加法（`AddPartialsEpilogue`）；
- epilogue 的语义；
- 选择哪种方向的依赖：AG 是"数据先到，GEMM 后读"，RS 是"GEMM 先写，数据后发"。

**5. 额外开销**

| 项 | 方向 | 量级 |
| --- | --- | --- |
| 计划构建 | 一次性，按形状缓存，主机侧 | — |
| launch | 与现在的 post kernel 相同；E11 证实后可以改为 IB 重放 | 待 E11 |
| 去掉每次投递的 done FENCE | 每个队列每次投递省一个同步包 | 远端写后 ~4.5 µs 的队列占用（不一定在关键路径上） |
| 消费侧 acquire | 每个对端 tile 多一次 agent-scope acquire | 小，但不是零，需要测 |
| GEMM-RS 的阻塞队列 | 现在 8 个队列在 GEMM 期间都阻塞在 POLL 上 | 按 E04 初步数据可能使并发拷贝慢 ~1.5×；E09 确认后，计划构建器会限制同时阻塞的队列数 |

**6. 能否更低侵入**

能。整个集成契约只有两个钩子：tile 开始前 `wait_acquire`，tile 写完后 `signal_release`。

- Zero 自己的 GEMM 已经有这两个钩子。
- 对**不能修改的外部 GEMM**（hipBLASLt、CK），可以退化到 kernel 边界粒度：把 GEMM 按 chunk 拆成多次 launch。

- 生产方向（GEMM → 传输）：每个 chunk 之后由一个极小的 kernel 加计数，SDMA 预投递的等待照常工作。
- 消费方向（传输 → GEMM）：每个 chunk 的 launch 之前用 `hipStreamWaitValue64` 在 CP 上等 SDMA 的到达 signal。实测 SDMA 写后 ~2.2 µs 放行，不占 CU（[04](04-experiment-results.md) streamwait，08 候选 4）。

代价是多次 launch 的开销和每个 chunk 的尾部效应，换来 GEMM 零修改。

## Scenario C · ZeroMoE（规划中，未实现）

**1. 现状**

- 仓库里没有 ZeroMoE（`docs/architecture.md` 标注为 planned）。
- Turbo 的 MoE 通过 `ZeroEPTokenDispatcher` 使用 ZeroEP：dispatch → wait（全量到达）→ grouped GEMM（Turbo 的实现）→ combine。
- 两个全屏障：GEMM1 要等全部 token 到达；combine 要等 GEMM2 全部完成。
- Zero GEMM 没有多 expert 的 grouped 变体（`GroupedSchedule` 只是 GROUP_M 顺序）。

**2. 新 Runtime 怎么支持（设计推演）**

Dispatch + GEMM1，expert 级流水：

- 计数交换后，每个源 rank 知道自己发往每个 (目的 rank, expert) 的行数和接收端偏移。
- 发送端把行按 expert 分段，每个 (源, expert 组) 段后面跟一个 signal（ATOMIC 加到接收端本地的 expert 到达计数）。
- 接收端 grouped GEMM1 中 expert e 的 tile 在开始前 `wait_acquire(arrive[e], n_sources)`。
- tile 按 expert 顺序排列，与发送端的段顺序一致，让早到的 expert 先算。

GEMM2 + Combine：

- 行 → 源 rank 的映射在路由后已知。所以 dispatch 之后、GEMM2 之前，可以由 CU 在设备侧生成一个**带等待的动态计划**：每个 expert 组的回传条目等待该组的 GEMM2 完成计数（`≥`），然后写回源 rank，再加源端的到达计数。
- 计划在 GEMM2 运行时由 SDMA 自行推进。

粒度选择：

- **expert 级**（每 rank 8–32 个 expert 组）比 tile 级合适：
  - 信号数可控；
  - combine 回传的行在 token 序上是分散的，tile 级拆分会把段切得太碎（包数和信号数都上升）。
- 信号要按批：每个远端信号在队列上占 ~4.7 µs。例如 8 个 expert 组 × 3 个 peer = 24 个信号，分到 8 个队列上，每个队列约 14 µs 的信号时间。如果整个 dispatch 只有几十 µs，这个开销很显著，所以要合并成更少的 expert 组。

动态路由与 GEMM 调度的关系：

- 到达顺序不确定。静态的"按 expert id 排 tile + 等待"在最坏情况下会让先到的 expert 等后到的。
- 动态取 tile（GEMM 内部用原子取下一个就绪的 expert）可以消除这种等待，但要修改 grouped GEMM 的调度，侵入性高。
- 建议先做静态顺序，并测量等待时间的分布，再决定是否值得做动态取 tile。

**3. 可复用**

ZeroEP 的路由、计数交换和 slot 协议；Zero GEMM tile；Runtime 的 writer、signal、动态计划；collective GEMM 的钩子写法。

**4. 必须留在算子层**

- 路由与容量；
- expert 分组与顺序；
- grouped GEMM 的 schedule（每个 expert 的 tile 范围）；
- combine 的 top-k 加权求和；
- 前向和反向的数据布局（反向时 dispatch 和 combine 互换角色）。

**5. 额外开销**

- 信号数量：(源 × expert 组) 个远端信号，需要按批控制，见上文的估算。
- combine 的动态计划同时有多个队列处于阻塞等待状态，受全局阻塞预算约束（E09）。
- 接收端按 expert 分段写入，可能需要改变 staging 布局：从按源排列改为按 expert 排列，这是算子协议的变化。
- 现有"wait 阶段 CU 忙等"可以被 GEMM tile 的按需等待替代：等待从整个传输期间缩短到 tile 开始前。

**6. 对 grouped GEMM 的侵入程度**

| 方式 | 修改 | 粒度 |
| --- | --- | --- |
| Zero grouped GEMM（需要新写）+ 两个钩子 | schedule 加 per-expert `wait_acquire`，epilogue 加 per-expert `signal_release`；mainloop 不动 | expert 或 tile |
| 外部 grouped GEMM（Turbo / CK / hipBLASLt），按 expert 组拆分 launch | GEMM 不改；每组之前用 `hipStreamWaitValue64` 等到达 signal（实测 ~2.2 µs、不占 CU；多 stream 并发等待未测），之后加计数 | expert 组（kernel 边界） |
| 外部 grouped GEMM，不拆分 | GEMM 不改 | 只有全屏障，即现状 |

结论：ZeroMoE 不需要一个新的全局调度器。它需要的是：

- Runtime 的 signal 和动态计划；
- grouped GEMM 上的两个钩子，或者按 expert 组拆分 launch。

最大的未知是 expert 级流水的实际收益：要看真实路由分布下各 expert 的到达时间差，以及 GEMM 能否用早到的 expert 填满 CU。这需要一个原型来测量，见 [09](09-implementation-roadmap.md)。
