# 09 · 分阶段实现路线

原则：

- **先测、再统一、后优化。** 每个阶段都有可以检查的退出条件。
- 正确性修复与性能改动分开提交。
- 每个阶段结束时，现有测试和基准不能回退（基准波动在噪声内，噪声由同一机器上的重复运行确定）。
- 只改 gfx1250 路径；gfx950 路径保持原样并继续能编译。
- 现有 GEMM kernel 的 mainloop 不改。
- 所有工作在独立分支上进行，不自行合并。

## P0 · 第二批实验（不改生产代码）

在 `zero/benchmark/runtime/` 中完成 [03](03-experiment-plan.md) 的 E08–E17，结果追加到 [04](04-experiment-results.md)。

| 优先级 | 实验 | 决定什么 |
| --- | --- | --- |
| 1 | E12 后续：2.7 ms 的机制；收发不相交时的偶发长尾 | 有没有不依赖引擎分组的规避方法。E12 本身已完成：卡顿在真实 AG/A2A 上复现，`num_queues ≤ 8` 和收发引擎分组保留为硬规则 |
| 1 | E09 阻塞队列的全局代价 | 阻塞预算的默认值；GEMM-RS 现有模式是否需要改；与"多队列掩盖远端信号"的取舍 |
| 2 | E10 分块流水模型 | 计划构建器选块大小和队列数的规则 |
| 2 | E15 SDMA→SDMA 数据校验、消费侧 acquire | 内存序模型的两条边 |
| 2 | E17 WS 的比较函数 | WS 能否承载 `≥` 语义 |
| 2 | E18 ATOMIC / FENCE / POLL 的内存字段（P1 时发现 Zero 与 ROCr 的写法不同） | P1 第一项修复改哪个包、怎么改 |
| 3 | E11 IB 重放 | 静态计划用 IB 还是直接写 ring |
| 3 | E08 同引擎远端同步、E14 原子信号分散 | lease 的引擎规则；signal 池布局 |
| 3 | E13 完整算子 CU 成本（含有效的 CU 拷贝对照） | 候选 4、5 的收益上限 |
| 4 | E16 POLL 超时 | watchdog 能否依赖硬件超时 |

**退出条件**：[06](06-proposed-runtime.md) 中标注"待 E0x"的默认值全部确定，或者明确记录为仍然未知并给出原因。

**进度（2026-12-14）**：完成。E08–E18 和追加的 R1–R3 都已运行，结果在 [04](04-experiment-results.md)，06 中的默认值已更新。对设计影响最大的三项：

- R1、R3：卡顿来自活跃队列超过 16，取消按收发分引擎，改为 lane 加活跃预算（见下面 P2 的修正）；
- E09：阻塞本身没有全局代价，取消 `may_block`；
- E15：消费侧必须 acquire。

仍然未知的三项见 [03](03-experiment-plan.md) 第二批开头。

## P1 · 硬件抽象层与统一投递（行为不变）

交付：

- `csrc/runtime/sdma/gfx1250/packets.cuh` 增加 WS、FENCE_64B、COND_EXE、INDIRECT、MULTICAST 的编码，字段注释对应 ROCr `sdma_registers.h`。
- 新增 L1 `reserve / emit / commit`（header-only）。commit 是唯一写 wptr 和 doorbell 的地方，arch 层的 release 只在这里。
- gfx1250 路径上的 7 个 doorbell 位点改用 commit：
  - `ep/gfx1250/post.cuh` 2 个；
  - `ep/combine.cuh` 3 个（两种架构共用，commit 要能在 gfx950 上展开为原来的序列）；
  - `collective/zero_collective.cu` 2 个。
- `ep/gfx950/post.cuh` 的 2 个位点保持原样。
- 两项正确性修复，**单独提交**：
  - `put_atomic_add64` 设置 CPV；
  - AG-GEMM、A2A-GEMM 消费侧在自旋后加 acquire（E15 先确认必要性，并测量每个 tile 的开销）。

验证：

- `zero/tests` 全部通过；
- EP、collective、collective GEMM 的现有基准在噪声内不变；
- 用反汇编或 `--save-temps` 检查投递路径的 VGPR/SGPR/LDS 用量不增加。

**退出条件**：gfx1250 上没有手写的 wptr/doorbell 序列；两项修复各自有测试。

**进度（2026-12-13）**：

- 编码、L1 `reserve / commit`（`runtime/sdma/ring.cuh`）和 7 个位点已完成；`csrc` 中写 wptr/doorbell 的只剩 `commit` 和 `ep/gfx950/post.cuh` 的 2 个位点。
- 静态验证：gfx1250 构建的 52 个 kernel 的 VGPR/SGPR/LDS/scratch 与改动前逐项相同；投递 kernel 的反汇编只有寄存器重命名和调度差异（指令数 ±2，end 改由各线程在 barrier 前算出，少了 barrier 后的 LDS 读）；gfx950 编译通过。
- 待 GPU：`zero/tests` 与 EP、collective、collective GEMM 基准（改动前后对比）；两项正确性修复。
- 第一项修复（`put_atomic_add64` 设置 CPV）改为先跑 E18：按 ROCr 在 gfx12.5 上的包布局，ATOMIC 没有 CPV 位，Zero 现在的编码已经是 scope = SYS，置位 24 是写 temporal hint；反倒是 FENCE、POLL 和 ROCr 的写法不同（02 §7 第 2 条）。E18 的结果决定改哪个包、怎么改。
- 2026-12-14：GPU 验证通过，P1 的性能与基线相同（EP、collective；T=1024 有一次长尾）。E18 显示四种编码没有可观测差别，第一项修复取消，编码不改。E15 证实第二项修复（AG-GEMM、A2A-GEMM 消费侧加 acquire）必要，单独提交。

## P2 · QueueRegistry、Lease、Context

交付：

- 每进程每卡一个 Registry，初始化时一次建好预算内的队列，按引擎创建，失败时报告。
- 检查初始化顺序：Registry 必须在 ROCr 首次 SDMA 拷贝之前创建，否则给出明确错误（E06 的行为）。
- Lease 独占、绑定 stream、`may_block` 计入全卡预算。
- EP 改为每个 `(device, group, stream)` 一个 context（修复键里没有进程组的问题）；collective 和 collective GEMM 使用自己的 context。
- 按 E12 的结论按类分配引擎：会预投递等待的队列（W）和纯发送队列（S）不共用引擎，每类最多 8 个引擎；`num_queues ≤ 8` 的断言改由 Registry 的分类检查代替，语义不放宽。
- 调试 watchdog：读 rptr/wptr 和 signal，停滞时解码 rptr 处的包并打印。

验证：

- EP 与 collective GEMM 在不同 stream 上同时运行，lease 不相交，结果正确；
- 预算超出时报错；W / S 两类队列落到同一引擎时报错；
- watchdog 能在人为制造的挂起（等待一个永远不会写的 flag）中给出正确诊断。

**退出条件**：`queue_pool` 的进程级 map 被 Registry 替代；没有两个 context 共享同一个队列。

**进度（2026-12-13）**：代码完成（`csrc/runtime/sdma/registry.cuh`），只改 gfx1250；gfx950 保留 `queue_pool`，行为不变。与上面交付的差别：

- 队列不在初始化时一次建好，而是第一次 lease 时按需创建，归还后留给下一个 lease 复用（稳态下不再创建）。原因：EP 的 ring 大小随配置变化，初始化时不知道。
- EP 的 context 按 `(device, group)` 划分，不按 stream：同一 group 的所有 pool 共用一个 lease，换 stream 投递时由 `Lease::order` 用 event 等待上一个 stream（capture 时跳过）。EP 的 staging/epoch 协议本身依赖单一的 stream 序，每个 stream 一组队列并不能让它并发。
- `may_block` 按整个 W lease 计（W lease 的每个队列都可能等待）。默认预算：每引擎 4 个队列，全卡 16 个 W 队列，环境变量可调（`PRIMUS_TURBO_ZERO_SDMA_*`）。E09 之后再定。
- 分类按引擎区间强制：S 在引擎 0..7，W 在 8..15，越界的 lease 被拒绝。EP 改到 S 引擎，默认 8 个队列（原来 16 个，引擎 i % 16）；collective 的 send poster 为 S，receive poster 改从引擎 8 开始（原来从 `num_queues % 16` 开始；8 个队列时相同）；GEMM-RS 的 gated push 移到新的 W poster。`num_queues ≤ 8` 的 Python 断言删除，由 Registry 拒绝。
- 例外：与 receive poster 在同一次 launch 中投递的等待——GEMM-A2A 的 notify、单跳 AG/A2A 的 send 等 READY——仍在 S 引擎上。把它们移到 W 引擎，会让同一次 launch 里两个等待的队列共用引擎，这正是 E12 卡顿的时序（两个 doorbell 同时敲响，引擎停在其中一个的 POLL 上）。另一个与它们同时运行的 EP（不同 stream）只在 doorbell 恰好早于 POLL 开始时受影响（E04）。彻底消除要等 P3（notify 并入计划）或 E12 后续实验给出机制。
- 测试：`tests/runtime/test_zero_sdma_registry.py`（分类、预算、复用、EP 按 group 的 context、watchdog），`test_zero_ep_collective_interleave` 加上 EP 在独立 stream 上与 collective 并发的轮次，collective 测试加上 `num_queues=9` 被拒绝的用例；`num_queues=16` 的用例改为 5。
- 静态验证：gfx1250 构建的 52 个 kernel 的资源与 P1 相同（只改了主机侧）；gfx950 编译通过。
- 待 GPU：上述测试；EP 8 队列（S 引擎）对比原 16 队列的基准；GEMM-RS（W poster）与 collective 基准对比。EP 的 `kPostWin` 是按 16 个队列调的，需要重新确认。

**GPU 验证与修正（2026-12-14）**：

- GPU 验证：P2 测试通过。
- 性能：EP 默认 8 个队列比基线慢 13–37%；16 个队列放在 8 个 S 引擎上与基线相同。所以 EP 受队列数限制，不受引擎数限制。
- R1、R3 推翻了按类分引擎的依据：E12 的卡顿来自活跃队列超过 16，与收发是否共用引擎无关（06 §3.1）。
- 修正后的交付（替换上面的分类和 `may_block`）：
  - **lane**（06 §3.2）：一组独占的队列，带名字和设备侧游标。同一 lane 上的投递串行，换 stream 时用 event 等待，即现在的 `Lease::order`。
  - **活跃预算**：所有 lane 的队列数之和不超过 16，创建时检查，超出报错。默认一个 16 个队列的 lane。
  - 删除按引擎区间分类（S 0..7、W 8..15）和 W 队列预算；队列分散到 16 个引擎上，每引擎 1 个。
  - EP 默认恢复 16 个队列。
  - collective 在 lane 里自己划分队列：send 用前 8 个，receive 和 gated 用后 8 个。
  - EP 与 collective 共用同一个 lane 需要统一的 ring 空间约定，collective 的 done FENCE 要先去掉。在那之前，两者各用自己的 lane，默认各 8 个，或者在 EP 不与 collective 同时存在时给 EP 16 个。具体按训练步里的实测选。
- 验证：
  - EP 16 个队列的基准回到基线；
  - 两个 lane 合计超过 16 时报错；
  - EP 与 collective 在不同 stream 上并发时没有 2.5 ms 的卡顿；
  - 训练步时间不劣于基线。

**lane 修正的进度（2026-12-15）**：代码完成，已在 4 卡上验证，实现见 06 §3.2 "P2 修正的实现"。与上面计划的差别：

- lane 先做成投递顺序域加预算，lease 仍各有自己的队列。所以 EP 和 collective 不必等 P3 就能放在同一个 lane 上，默认就是一个 `main:16`。不再采用"各用一个 8 队列 lane"的过渡方案。
- collective 的队列数按 lane 取默认值（`min(8, lane / 2)`）。超过 lane 的检查放在投递时：同一次 launch 的两个 poster 合计不超过 lane。原来是创建时按引擎区间拒绝。
- 测试：
  - `test_zero_sdma_registry.py` 改为：lane 合计超过预算时报错（包括 `ACTIVE_QUEUES=15`）；lease 和成对 launch 都要放得进 lane；同一 lane 跨 stream 按投递顺序执行，不同 lane 互不等待；EP 的默认队列数跟随 lane；每引擎预算、复用、watchdog 保留原样。
  - collective 测试里 `num_queues=9` 改为在成对投递时被拒绝（18 > 16）。
- 新基准 `benchmark/runtime/ep_collective_overlap.py`：EP 一层的 dispatch + wait + combine 和 `zero_all_gather` 分别跑在两个 stream 上，与各自单独跑对比。三个循环都是连续迭代，避开 R4 的闲置启动延迟。
- 编译：gfx1250 和 gfx950 都通过，警告数与修正前相同（e15-01）。
- 测试（e15-02，4 卡，`results/mi455x-20261215/tests_summary.txt`）：
  - registry 8 个；
  - `tests/runtime` 16 个，其中 EP 与 collective 在两个 stream 上同时跑的交错测试在 2 卡、4 卡上都通过；
  - `tests/collective` 24 个，`tests/ep` 4 个；
  - collective GEMM：pytest 3 个，4 卡的 A2A-GEMM、AG group、collective GEMM 都通过；
  - 跳过的都是需要 8 卡的用例；
  - 唯一的失败是 `test_zero_rs_group` 的 `launch_tiles` 断言，从 P1 起就有，与本修正无关。
- 性能（04 R5）：
  - EP 改回 16 个队列，dispatch 比 P2 默认的 8 个队列快 12–27%，与 P2 下 16 个队列放在 8 个引擎上的结果相同；
  - EP 与 64 MiB all-gather 同时跑时，lanes 默认配置比两者先后跑只多 3%，而且很稳；
  - P2 下 EP 用 16 个队列时有 32 个活跃队列，同时跑反而比先后跑慢 33%；
  - 拆成两个 lane 并发时有快、慢两种稳态，暂不作为默认。
- 训练步（04 R6，`bench_moe_ep.py`，EP4，4 层）：
  - lanes 与原始基线持平（中位数 76.6 ms），P2 慢 1.2%，差别全部来自 EP 的队列数；
  - 训练步本身有 1–26% 的步慢 5–30 ms。来源是平台的整卡周期性停顿，不是 Runtime，DeepEP 也有；
  - 所以训练步的退出条件按中位数判断，同时记录长尾比例。

## P3 · Signal、静态计划、Push/Xfer 合并

交付：

- 统一 Signal：64 位，`≥` 比较，每个 signal 独占 cache line，放在读端，设备侧 epoch。
- GEMM-RS 的相等比较改为 `≥`（修复永久挂起风险）。
- 去掉每次投递的 done FENCE：ring 空间统一用 rptr，完成只用显式 signal。
- `ctx.retain(tensor, until=signal)`，覆盖 GEMM-RS 每次调用分配的 stage。
- 计划构建器：Item + Policy（`per_link`、`blocks`、`order_rot`、轮转）；构建时检查无环、同时活跃的队列不超过 lane、ring 容量。按形状缓存。默认的块和信号粒度按 E10 的实测（06 §8）。
- Push 和 Xfer 合并到同一套 Item 投递，删除平行实现。
- 几百个包以上的计划，`launch` 改为补丁 + INDIRECT（E11）。
- 去掉 done FENCE 之后，EP 和 collective 可以共用同一个 lane（06 §3.2 第 6 条）。
- 对称注册的销毁带 barrier，被计划引用时禁止销毁。

验证：

- 4 个 collective GEMM 和 AG/RS/A2A 的正确性测试；
- 至少一个算子在 CUDA graph capture 下正确运行多次（验证设备侧 epoch）；
- 端到端时间不劣于 P2；如果有提升（done FENCE、阻塞预算），按 E09/E10 的预测解释差异。

**退出条件**：`zero_collective.cu` 中只剩一套投递实现；主机侧不再持有 epoch。

**进度（2026-12-13）**：先做了不依赖 P0 数据的两项正确性修复（各自单独提交，只改 gfx1250）：

- GEMM-RS 的 push 和 GEMM-A2A 的 notify 等 tile 计数器时改用 `≥`（与 flag 的轮询相同）。计数器只增不减，低 32 位回绕前整组重新开始，主机与设备一致时条件不变；计数器越过目标时不再永久挂住队列。测试 `test_counter_gate_at_least`。
- `ZeroWorkspace.destroy` 用 `symm_mem.destroy(barrier=True)`：等所有 rank 关掉映射再释放本地 heap，否则下一次扩容可能复用不能导出的内存。调用方本来就是集合式的（destroy 先做 barrier），没有新增要求。扩容路径由 `test_zero_collective_gemm_gfx1250` 的多次扩容覆盖。gfx950 有同样的隐患，按约束未改。
- 复核：GEMM-RS 每次调用分配的 stage 目前没有正确性问题——`pusher.join()` 让 stream 等到所有拷贝完成，stage 的回收在 stream 序之后。`retain` 只在去掉 join（异步完成）之后才需要，留给计划构建器。
- 计划构建器、去掉 done FENCE、设备侧 epoch、Push/Xfer 合并、INDIRECT 依赖 E09/E10/E11/E14/E17 的数据和 P1/P2 的 GPU 验证，GPU 可用前未开始。

**进度（2026-12-15）**：

- **P3a 去掉每次投递的 done FENCE**（26194da9，只改 gfx1250）：
  - ring 空间只用 rptr。投递不再等上一次投递完成。rptr 在主机内存里，`DeviceQueue::r` 记住上次读到的值（不会超过引擎的实际位置），这个值还够用时 `reserve` 不再读 rptr。
  - `post(..., signal)`：collective GEMM 的 group 算子里，最后一个 push 之前的那些不带 done FENCE；join 检查最近一次投递带了 signal。
  - 带 signal 的投递里没有包的队列：引擎已经空闲（done 已到 seq − 1）时由 kernel 直接写 done，不敲 doorbell；否则给它 done FENCE。
  - 第一版的空队列也拿 done FENCE、敲 doorbell，3 轮里 1 MiB 以下中位数慢 0.4 µs，AG 1 MiB 慢 1.5–3 µs。提交的版本见下面的验证。
  - 验证（e15-02，与 HEAD 交替跑）：
    - 正确性测试通过，新增 `test_chain_signals_last`。4 卡 rs_group 失败，但 HEAD 上也是同一个 `launch_tiles` 断言，与本改动无关；
    - collective AG/RS/A2A 与 HEAD 相同：1 MiB 以下 7 轮，中位数 +0.5%，每个点都在 HEAD 自身 7 轮的范围内；4–64 MiB 3 轮，中位数 −0.2%；
    - EP 训练步（`bench_moe_ep.py`，T=8192，2 轮）76.92 ms 对 76.95 ms。
  - 定位是统一和正确性，不声称训练步收益。
- **R7（04）**：在持续跑的 GEMM 旁边，Zero 的 join 驻留一个 wave，约让 GEMM 慢 10%；Zero 自己的投递 kernel 要排队等 CU 槽位，数据量小时这部分固定延迟占比大。join 和投递改到 CP 侧（`hipStreamWaitValue`、主机或 CP 投递）列为 P4 候选，要在训练步上验证。
- **P3b 统一 Signal：以审计收尾，不改代码**（06 §6.1 "现状"）。gfx1250 上所有完成信号都已经用 `≥` 或带回绕处理的 `≥`；"每个都独占 cache line"按 E14 修正为按写端区分（原子写的独占，FENCE 写的紧排），只有 EP 到达字是原子写却紧排，影响【未知】；信号放在读端；CU 读数据前先 acquire。只有"64 位"没做到：SDMA POLL 只比较 32 位，每处都由主机检查上限、整组重新开始或回绕处理兜底。改成 64 位 SDMA 等待和统一成一个类型都没有正确性或性能收益，暂不做。

**进度（2026-12-16）**：

- **Push/Xfer 合并**（只改 `zero_collective.cu`，主机 API 和 binding 不变）：两套 block 函数和两个 kernel 合成一个 `post_block<Items>`。`PushItems` 和 `XferItems` 只回答"队列 i 的第 k 个条目搬什么"（06 §4.3 的 Policy），每个条目是 `[POLL] → COPY×n → FENCE×m`。两种投递原有的四处差别作为 Items 的常量保留，所以两个架构写出的包按代码应逐字相同（未做 ring 内容比对）：
  - Push 的条目大小一致，直接按 k 算偏移；Xfer 的条目大小不一，用前缀和；
  - gfx950 上没有条目的队列：Xfer 由 CU 写 done，Push 照旧发 done FENCE；
  - commit 的 release：Push 用 `Engines`，Xfer 用 `System`（gfx950 上后者是 L2 回写）。

  主机侧四个入口共用一个 launch。新增一个检查：`blocks` 模式要求 `chunk_bytes > 0`（原来允许，但会发出 0 字节的 COPY）。Push 的 post kernel VGPR 从 32 到 44，没有 scratch。gfx950 只验证了能编译。
  - 验证（e15-02，重启后）：正确性测试与 HEAD 相同（4 卡 `rs_group` 照旧是 `launch_tiles` 断言）。CP join 下 RS=5 时 `test_chain_signals_last` 失败，HEAD 一样：这个测试数投递次数，没考虑编号清零，RS=7 时两边都通过。
  - 性能（与 HEAD 交替）：A2A collective GEMM（Push）3 轮 26 个点，中位数 +0.1%，范围 −1.4% 到 +1.1%。collective（Xfer）3 轮 36 个点，中位数 +0.7%。其中 a2a 1/4 MiB 在三条路径上高 4–6.6%，来自 3 轮里的 2 轮，呈两种稳态（R5）。0.25–4 MiB 加跑 8 轮后，中位数 −1.2%，18 个点里只有 1 个在 HEAD 的范围外。结论是没有退化，结果见 `results/mi455x-20261216/push_xfer_merge`。
  - P3 退出条件里的"`zero_collective.cu` 中只剩一套投递实现"已经满足；"主机侧不再持有 epoch"还没有。
- **修复 4 卡 `zero_gemm_rs_group`**（只改 gfx1250）：
  - 原因：它把 GEMM 拆成两次 launch，先算对端 tile `[0, peer_tiles)`，再算本卡 tile；gfx1250 的 `launch_tiles` 自 fa2fa991（12-12）起要求一次启动全部 tile，所以这个算子在 gfx1250 上一直失败，P1 以来记录的 `launch_tiles` 断言就是它。
  - 修复：kernel 加一个 `first` 参数，grid 取 `count`，mainloop 不动。
  - 测试 `test_zero_rs_group.py` 在 gfx1250 上跳过 wgrad 用例（`zero_gemm_wgrad` 只有 gfx950 有）。
  - 验证：修复后测试全部通过（同一个测试在 HEAD 上仍报断言），其余正确性测试不变。`bench_zero_gemm_tile.py` 单卡 3 轮交替，几何平均 432.7–434.1 µs，HEAD 是 432.3–434.4 µs。
  - `bench_zero_vs_cu.py` 的每个算子都带 wgrad，是 gfx950 的基准，在 gfx1250 上仍然跑不通。
- **P3c 设备侧 epoch**（只改 gfx1250；设计见 06 §6.4 "现状"）：
  - AG/RS/A2A 和 4 个 collective GEMM 可以被 CUDA graph capture。从第一次被 capture 的调用起，post、reduce、GEMM kernel 从 workspace 的 epoch 字读 epoch（以主机值为下限），`join_call`（一个 kernel：等各 poster、清零本次的计数器、推进 epoch）把它存回。poster 被 capture 后在设备上给投递编号；CP join 对它永久关闭。
  - gfx1250 的 tile 计数器改成按次目标，由 `join_call` 清零，不再由主机累计。
  - capture 前提：每个形状先 eager 跑一次。capture 中建队列、建计数器、扩 workspace 都会报 "run one eager step before CUDA graph capture"。
  - 测试：`test_zero_collectives_gfx1250.py` 的 `graph_capture` 替换原来的 `graph_capture_rejected`。它把 AG（push、一跳）、RS、A2A（pull）、ag_gemm、gemm_rs、a2a_gemm、gemm_a2a 捕获进一个 graph，每次 replay 换输入，replay 之间插 eager 调用，两次 replay 之间不同步，最后检查设备 epoch 正好前进了调用次数。首次调用在 capture 中被拒。
  - 性能（与 HEAD 交替 4 轮）：collective 36 个点中位数 −0.5%，A2A GEMM 26 个点 +0.1%，AG/RS GEMM 28 个点 +0.2%（其中 comm 部分稳定慢 0.3–0.4 µs）。
    - 第一版每个 kernel 都读设备 epoch 和 seqs：collective +5.5%（小消息约慢 2 µs），GEMM +0.7–0.8%。
    - 改成 eager 用主机值、首次 capture 才切到设备：+2.9%。
    - 去掉 eager join 写 epoch：+2.4%。
    - 再去掉 eager post kernel 写 seqs，`join_call` 改成静态下标读 kernel 参数（动态下标会变成串行的 global load）：持平。
    - 结果和逐步的对比在 `results/mi455x-20261216/device_epoch`。
  - 验证：
    - GPU 0 在第一次验证时（CP join 下的 `test_ring_wraps`）出现 SDMA ring 超时，连带 7 次 GPU reset。之后在 GPU 0 上单独重跑，HEAD 和新代码都能通过，GPU 3 上 10/10 也没有复现。
    - reset 之后 GPU 0 在纯 torch 的 clone/compare 里也有随机字节错误，所以之后的验证都在 GPU 3、2、1 上（3 卡）。collective GEMM 的基准用 2 卡，因为模型头数不能被 3 整除。
    - CP=0、CP=1、CP=1 + RS=7 三种模式的正确性测试全过。
    - gfx950 能编译；与 HEAD 的 ISA 只差 kernel 参数偏移和分支布局，没有新增访存指令。EP 代码没改。
  - 已知问题（与本改动无关）：`test_zero_collective_gemm_gfx1250` 的 `zero_gemm_rs` 偶发结果错误。3 卡 CP=0 各跑 20 次：HEAD 19/20，新代码 20/20；新代码在验证里也遇到过一次，同样约 10 万个元素超差。后来查明不是 Zero 的问题，见下面的"`zero_gemm_rs` 偶发错误"。
  - P3 退出条件"主机侧不再持有 epoch"按上面的方式部分满足：capture 之后主机不再持有，但 eager 路径保留主机值，否则单算子会退化。
- **计划构建器**（`primus_zero.collective.plan`。设计和差别见 06 §4.4 "现状"，检查见 06 §6.5 "现状"）：
  - 范围：AG/RS/A2A collective 和 4 个 collective GEMM，每个算子一个 describe 函数。计划按形状为全组建一次，检查后缓存。launch 调用原来的 pusher 投递，packet 不变。
  - 检查：
    - 每个被轮询的信号都有生产者，而且只有一个；
    - 等待图无环，跨 rank 一起检查；
    - 同一段字节的两次访问（至少一次是写）必须由信号排序。
    ring 容量和 lane 的检查留在 C++ 的每次投递里。
  - Python 改动对 gfx950 也生效，但输出不变：按投递、join、kernel 调用逐项比对，gfx1250 的 1472 例、gfx950 的 448 例与 HEAD 完全相同。
  - 主机开销（4 rank，eager）：collective 每次调用少 0.6–1.6 µs，collective GEMM 多 0.3–0.4 µs。
    - 第一版每次调用都建计划对象、按关键字投递，collective GEMM 多 0.5–1.1 µs。
    - 改成模块级 describe 函数、按 pusher 缓存解析好的位置参数之后，降到上面的数。
  - 验证（4 卡：GPU 0 在别人重启机器后恢复，torch 拷贝比对 0 字节错误）：
    - CP=0 和 CP=1 下正确性测试全过，其中新增 42 个主机侧计划测试；
    - 与 HEAD 交替跑 4 轮（GPU 与 3c 相同）：collective 36 个点中位数 +0.02%，A2A GEMM 26 个点 +0.00%，AG/RS GEMM 28 个点 +0.00%；
    - dmesg 里 GPU 1 有 gfx block 的已纠正错误（CE），出现在验证之前，验证和 A/B 期间没有新增，也没有 reset；
    - 结果在 `results/mi455x-20261216/plan`。
  - 没做：
    - IB/INDIRECT；
    - EP（条目在设备上动态生成）；
    - `retain`（join 仍是同步的）；
    - 跨调用的复用由 epoch 和 join 保证，计划不检查；
    - 全局计划缓存没有上限，形状多的话会一直增长。
- **`zero_gemm_rs` 偶发错误：错的是测试的 torch 参考值，平台的 GEMM 当时不可靠**（结果在 `results/mi455x-20261216/gemm_rs_flake`）：
  - 复现：把 back-to-back 的 AG/RS 序列在一个进程里重复 300 次，4 卡约一分钟就会出现几次"错误"。
  - 每一次都是参考值错了，Zero 的输出是对的：
    - AG：bank 里收到的数据和输入逐字相同，用 bank 快照乘 b 重算，与 Zero 的输出一致；每次失败都伴随"同一个参考值连算两次结果不同"。
    - RS：出错时重新算参考值，第二次与第一次相差 12–15 万个元素，Zero 的输出与第二次完全一致。
  - 不用 Zero 也能复现：
    - 单进程 torch fp32 GEMM 连算两次，偶尔结果不同，最大误差 3–6，按 32 行成块；
    - 4 卡并发时进程频繁因 GPU 页错误（`HSA_STATUS_ERROR_MEMORY_FAULT`）崩溃，4 张卡都有；
    - 只做显存拷贝和比较、不做 GEMM，则没有错误。
    - 是硬件还是 gfx1250 上的 BLAS 库没有确定。同一天早些时候的验证和 A/B 没有遇到，问题时有时无。
  - 影响：平台修好之前，拿 torch GEMM 做参考值的正确性测试可能误报，Zero 自己的 GEMM 也可能受影响（这次没观察到）。在这台机器上的结论要先复核平台状态。
- 接下来：IB/INDIRECT 不做——现有算子每次调用的包数大概率不到 E11 的几百个包门槛，用了反而首包多约 1.9 µs。

## P4 · 研究原型（按 P0 的结论选择）

每个原型都对比明确的基线，并报告实测收益，包括没有收益的情况：

| 原型 | 基线 | 度量 |
| --- | --- | --- |
| 候选 4：AG + hipBLASLt GEMM，chunk 级 launch + CP stream wait | 串行 AG → GEMM；Zero 融合 AG-GEMM | 端到端时间、GEMM 效率损失、多 stream 等待的影响 |
| 候选 5：EP dispatch 去掉 `wait_kernel` 忙等 | 现有 dispatch | dispatch 延迟；同期另一 stream 上 GEMM 的吞吐 |
| collective 的 join 换成 CP 等待（R7） | 现有 join kernel | 持续跑的 GEMM 在 collective 旁边的速度（R7：约 10% 来自驻留的 join wave）；collective 自身的延迟 |
| ZeroMoE expert 级流水（dispatch + GEMM1；GEMM2 + combine） | dispatch → 全量等待 → grouped GEMM → combine | MoE 层时间；各 expert 到达时间分布；信号数量的开销 |
| 候选 2：按模型选块大小和队列数 | 现有手调参数 | 小块流水的有效带宽 |

**进度（2026-12-15）**：collective 的 join 换成 CP 等待（04 R8），只改 gfx1250，默认关闭：

- 打开方式：`GPU_STREAMOPS_CP_WAIT=1`。这是 ROCclr 的变量，作用于整个进程：所有 `hipStreamWaitValue` 都变成 CP 等待，而且只接受 signal 内存。
- 打开后，join 是 poster signal 上的一个 `hipStreamWaitValue32`，传输期间 CU 上没有驻留的 wave。带 signal 的投递里，队列 0 在自己的 done FENCE 后面轮询其他队列的 done，然后写 signal。2^30 处重新编号。
- 4 卡、持续跑的 GEMM 8192³ 旁边跑 Zero AG sym（每 rank 1024 MiB）：GEMM 从 82% 到 86%，只拿回 R7 估计的约 10% 中的一半。
- 代价：
  - 单独跑时每次调用多约 5 µs，1 MiB 以下慢 11–22%；
  - 64 MiB 的 Zero AG sym 单独跑慢约 5%；
  - 关闭时与 HEAD 相同（7 轮）。
- 每个队列一个 CP 等待的版本，GEMM 能到 91%，但每次调用多约 60 µs（64 MiB 慢 25%），没有采用。两版差距的原因没有查清，见 R8。
- 训练步：collective GEMM 没有端到端脚本，收益只在算子级。EP 训练步不经过 poster 的 join，只验证了打开变量后训练步正常、时间相同（中位数 76.8 对 76.7 ms）。

**最终验证**：任何被采纳的性能改动，都要在真实 LLM 训练步中确认端到端收益，而不只是在单算子基准上。

- 训练步基线：`zero/docs/ep-buffer/bench_moe_ep.py`。它是按 Primus 训练方式搭的 DSV3 结构 MoE 层堆叠，EP4，测一次前向加反向的完整步时间，主要覆盖 EP。
- collective GEMM 还没有端到端训练脚本，这部分暂时只有算子级基准，结论里要写明这个缺口。
- 训练步要记录每步时间的分布和最大值，不只看中位数：R4 的闲置后启动延迟（1–13 ms）正好会在"CU 在算、SDMA 闲着"之后出现。

## collective 补全：SDMA AllReduce（2026-12-17）

独立 collective 原来只有 AG、RS、A2A。`zero_all_reduce` 分三步：AR-0 用 RS + 原地 AG 组合（只改 Python；≥ 128 MiB 与 RCCL 持平，≤ 16 MiB 0.54–0.68）；AR-1（已完成）一次调用，reduce kernel 每做完一个 piece 升起完成 flag，引擎 POLL 它把这片发给所有 peer（RCCL / Zero 几何平均 0.804 → 0.934，≥ 64 MiB 0.99–1.22；并发 GEMM 减速 +25% → +7.3%，RCCL +38%）；AR-2 给小消息的 one-shot 路径。设计与数据见 `docs/collectives/DESIGN.md` §9。

## 2026-12-14 起的安排（4×MI455X，3–4 天独占）

优先级依次是：研究（队列机制）、真实训练步上的收益、生产可用。

| 天 | 内容 |
| --- | --- |
| 1 | 队列机制研究（R1–R4）；离线分析 E08–E18；P0 结论写入文档 |
| 2 | P2 修正（lane、活跃预算、EP 16 个队列）；acquire 的正确性修复；训练步基线 |
| 3 | 计划层中和训练步相关的部分：去掉 done FENCE、统一 Signal、设备侧 epoch。每项都在训练步里测 |
| 4 | 计划构建器和 IB、合并 Push/Xfer；文档与研究结论 |

范围：基础层和计划层（06 §1）。设备侧补全的计划和 FlyDSL 主机投递的迁移只出设计。

## 范围外（本路线不做）

- gfx950 路径的统一（等 gfx1250 设计稳定后再评估）；
- 全局调度器、常驻 kernel；
- 多节点（RDMA）；
- Runtime 管理数据缓冲的分配。

## 依赖关系

```mermaid
flowchart LR
  P0["P0 第二批实验"] --> P1["P1 HAL + 统一投递"]
  P1 --> P2["P2 Registry / Lease"]
  P2 --> P3["P3 Signal / 计划 / Push-Xfer 合并"]
  P0 --> P4["P4 研究原型"]
  P3 --> P4
```

P1 只依赖 P0 中的 E15（acquire 修复是否必要）和 E18（编码修复改什么），其余部分可以与 P0 并行。P4 的候选 4 只需要 Runtime 的 signal，可以在 P2 之后提前开始。
