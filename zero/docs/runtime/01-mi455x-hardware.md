# 01 · MI455X（gfx1250）SDMA 硬件机制

本文回答"MI455X 上 SDMA 能做什么、代价多大、哪里不知道"。每条结论带证据等级：

| 标记 | 含义 |
| --- | --- |
| 【源码】 | amdgpu/amdkfd 驱动（DKMS 7.2.4，`/usr/src/amdgpu-7.2.4-2438686.26.04/amd`）、ROCr（rocm-systems develop，`amd_blit_sdma.cpp` / `sdma_registers.h`）或 Zero 源码里写明的事实。gfx1250 SDMA 没有公开的编程手册，开源驱动和 ROCr 是能拿到的最权威"文档" |
| 【实验】 | 本研究在 4×MI455X 上测得，数据见 [04](04-experiment-results.md)，原始日志在 `zero/benchmark/runtime/results/` |
| 【既有】 | `zero/docs/collectives/DESIGN.md` 等已有测量（方法不同，作为对照） |
| 【假设】 | 由上面推出、尚未直接验证 |
| 【未知】 | 没有依据，不能假设硬件支持 |

环境：4×MI455X，gfx_target_version 120500，SDMA IP 7.1.0，SDMA 固件 36150，内核 7.0.0-38，amdgpu 7.2.4，HIP 7.18，sched_policy=0（MES）。

## 1. 引擎与队列

### 1.1 数量与拓扑

- 每卡 **16 个 SDMA 引擎 = 8 XCC × 2**【源码】`amdgpu/soc_v1_0.c:1396 num_inst_per_xcc = 2`；KFD topology `num_sdma_engines 16`、`num_xcc 8`【实验 env.log】。内核环名 `sdma{xcc}.{inst}`，每个引擎挂在所属 XCC 的 GFXHUB 上【源码】。
- `num_sdma_xgmi_engines = 0`：没有"专用 xGMI 引擎"，16 个引擎都能走对端，peer io_link 的 `recommended_sdma_engine_id_mask = 0xffff`【源码/实验 topology】。
- **单个引擎就能跑满整卡 SDMA 带宽**：本地拷贝 ~1.10 TB/s、写一个 peer ~1.62 TB/s，1/2/4/8/16 个引擎、或同一引擎上 1–6 个队列都一样；16 个引擎逐个测，彼此差 <1.5%【实验 E01 bw / bwcheck】。瓶颈在引擎之外的共享资源，不是引擎本身。

### 1.2 每引擎队列数、分配与共享

- SDMA 7.1 每引擎 8 个队列，保留 2 个（paging、gfx），**用户可用 6 个/引擎，96 个/卡**【源码】`amdkfd/kfd_device.c:122-125`；MES `sdma_hqd_mask = 0xfc`【源码】`amdgpu/amdgpu_mes.c:193`。实测 `SDMA_BY_ENG_ID` 每引擎第 7 个队列返回 hsakmt 错误 6（NO_MEMORY），整卡正好 96 个【实验 E06 qcap】。
- 位图是**每卡一份、所有进程共享**的（包括 ROCr 自己的 blit 队列）【源码】`kfd_device_queue_manager.c:1925 allocate_sdma_queue`：
  - `SDMA` 类型取第一个空位，engine = id % 16；
  - `SDMA_BY_ENG_ID` 只扫 `start_engine + k·16`，没有空位直接 ENOMEM。
- 队列创建 ~6.7–7.8 ms/个（含 4 MiB ring 分配），销毁 ~4.4 ms/个【实验 E01 qcost】。**只能在初始化时建，不能放在调用路径上**。

### 1.3 调度、优先级、抢占

- MQD（`kfd_mqd_manager_v12_1.c update_mqd_sdma`）【源码】：
  - `MCU_WPTR_POLL_ENABLE=1`（:501）；
  - `CONTEXT_QUANTUM = sdma_phase_quantum = 32`（:512，`amdgpu_drv.c:189`）；
  - 用户队列开 `IB_ENABLE | SWITCH_INSIDE_IB`（:524-528），注释原文为"so one queue cannot starve the engine"；
  - 没有优先级字段。
- MES：`oversubscription_timer = 50`，`unmapped_doorbell_handling = 1`【源码】`mes_v12_1.c:760-761`。
- KFD 不给 SDMA 队列开 AQL，所以 `AQL_BARRIER_OR` 等 AQL 包用户用不了【源码】。
- **同一引擎上的多个队列是分时轮转的**，带宽平分：2/3/4/6 个队列各得 1/N【实验 E01 bw `0,0…`】。
- **一个队列卡在 POLL_REGMEM 上，不阻塞同引擎的其他队列**【实验 E04 hol】：
  - 1 个或 4 个队列轮询（flag 在本卡或对端），同引擎另一个队列的 4 MiB 拷贝仍在 doorbell 后 2.7–4.6 µs 开始、10–15 µs 完成，和放在别的引擎上一样；
  - interval 取 1、16、4096 都如此；
  - 轮询的队列越多，切换延迟略升（2.7 → 4.6 µs）。
- **但被阻塞的队列有全局代价**【实验 E04 hol_pollcost，初步】：
  - 引擎 0 上有 4–6 个队列卡在 POLL 时，**其他引擎**（4、8）上并发的 4 MiB 拷贝从 6.5–8 µs 变成 10–11 µs，约 1.5×；
  - interval 从 16 调到 65535（约 650 µs 一次）都一样，flag 在本卡或对端也一样，所以不是轮询读流量；
  - 同引擎上 4 个远端轮询者时，同引擎拷贝约 2×；
  - 机制【未知】；拷贝较短，需要用更大的传输复测。
  - 设计含义：预投递的"等待中"队列不是免费的，数量要控制。
- **收发队列共用引擎会卡 ~2.7 ms**【实验 E12】。DESIGN.md 记录过"num_queues > 8 时收发队列同引擎，每次 call 卡 ~2.8 ms"【既有】，上面的隔离实验没有复现，但真实 AG/A2A 复现了：
  - `num_queues = 16`（每个引擎上一个 send、一个 recv 队列）时几乎每次调用都多出一段 ~2.6–2.9 ms 的固定停顿；`num_queues` 为 9 / 12 时在大消息上出现；
  - 收发引擎不相交（4 / 8 个队列）时中位数正常，但也有偶发的 2–13 ms 长尾，来源未查清；
  - 机制【未知】。【假设】停顿时长与 POLL 的 `retry 0xfff × interval 0x10` 吻合，而 collective 的 send 和 recv 是同时敲 doorbell 的（隔离实验里被测队列晚 20 µs）；引擎可能只在新 doorbell 到达或 POLL 重试耗尽时切换队列。详见 [04](04-experiment-results.md) E12。
  - 设计规则：会预投递等待的队列与纯发送队列不得共用引擎，见 [06](06-proposed-runtime.md) §3.2。
- 引擎上的优先级（队列 priority 参数是否生效）【未知】：Zero 用 NORMAL，ROCr 用 MAXIMUM，MQD 没有对应字段。

### 1.4 进程内和 ROCr 共存

- **同一进程里 ROCr 的 SDMA 和 Zero 自建的 hsakmt 队列互斥**【实验 E06 qcap】：
  - `HSA_ENABLE_SDMA=1` 且 ROCr 先做过 D2D / peer 拷贝：之后 Zero 的 `hsaKmtCreateQueueExt` 一个都建不出来（错误 3，INVALID_PARAMETER）；
  - Zero 先建一个队列、ROCr 再拷贝：Zero 的队列照常执行，还能再建 95 个，而 ROCr 没占任何队列位，看起来是退回了 blit kernel；
  - `HSA_ENABLE_SDMA=1` 但 ROCr 还没拷贝过：Zero 能建满 96 个。
- 【假设】原因是进程里有两份 thunk：Zero 静态链接 `libhsakmt.a`，ROCr 自带一份，谁先建队列谁拿到 doorbell 等每进程资源。这正是现在要求 `HSA_ENABLE_SDMA=0` 的根因。统一 Runtime 必须把它作为显式约束，或者改为和 ROCr 共用同一份 thunk。
- 跨进程：两个进程在同一卡上拷贝，平分整卡上限（各 ~550 GB/s，同引擎或不同引擎一样）【实验 E06 coexist】。

## 2. Packet 能力

opcode（SDMA 7.1，`sdma_v7_1_0_pkt_open.h`）：NOP 0、COPY 1、WRITE 2、INDIRECT 4、FENCE 5、TRAP 6、SEM 7、POLL_REGMEM 8、COND_EXE 9、ATOMIC 10、CONST_FILL 11、PTEPDE 12、TIMESTAMP 13、SRBM_WRITE 14、PRE_EXE 15、GPUVM_INV 16、GCR_REQ 17【源码】。gfx1250 新增的编码在 ROCr `sdma_registers.h` 里【源码】。

| Packet | 用途 | 状态 | 实测 / 要点 |
| --- | --- | --- | --- |
| COPY_LINEAR (op1 sub0) | 线性拷贝，≤ 2^30 B/包 | Zero 在用；【实验】 | 单包固定开销 ~0.08 µs；≥ 256 KiB 达带宽上限 |
| COPY_LINEAR_MULTICAST (sub10) | 1 源 → N 目的（`num_of_destination` = N−1，≤1024） | 【实验】可用 | **不提高带宽**（3 peer 1.56 vs 分开拷 1.63 TB/s）；省源端读和包数 |
| COPY_LINEAR + WAIT/SIGNAL（DW0 bit30/31） | 一个包里：等 64 位字 == ref → 拷贝 → 信号字原子减（op 0x70） | 【实验】可用 | 等到 CU flag 后 3.9 µs 内完成 1 MiB；signal 让包变贵，见 §4 |
| 同上 + INDIRECT src/dst（bit20/21） | 执行时从内存读源/目的地址 | 【实验】可用 | 允许"计划不变、地址运行时给出" |
| INDIRECT (op4) | 执行一段预先写好的 IB | 【实验】用户队列可用 | IB 要 32 B 对齐，`ib_size` 以 DW 计；预构建、可重放的传输计划的基础 |
| COND_EXE (op9) | `*addr == ref` 才执行后面 N 个 DW | 【实验】语义符合 | 能按运行时值跳过一段包 |
| POLL_REGMEM (op8, mem_poll) | 等内存值满足条件 | Zero 在用；【实验】 | CU 写后 ~1.2 µs 放行（本卡），远端 flag ~6–8 µs；interval 单位 ~10 ns；`retry=0xfff` 等了 >2 ms 仍未超时 |
| POLL_MEM_64B (sub5)、FENCE_64B (sub2) | 64 位等待/写 | FENCE_64B【实验】可用；POLL_MEM_64B 未测 | |
| FENCE (op5) | 前序完成后写 32 位 | Zero 在用 | 跟在远端拷贝后面要 ~4.5 µs，见 §4 |
| ATOMIC (op10) | 原子操作 | Zero（EP）在用 | 【既有】远端原子占引擎一个往返 |
| TIMESTAMP GET_GLOBAL (op13 sub2) | 写 64 位全局时间戳 | 【实验】可用 | **和 CU `wall_clock64()` 同一时钟（100 MHz，速率比 1.000001）**，引擎和 CU 的时间可以直接相减 |
| GCR_REQ / USER_GCR (op17) | 缓存回写/失效 | 【源码】 | gfx1250 上 ROCr 不再用（scope 字段代替），见 §3 |
| TRAP (op6) | 触发中断 | 【源码】内核在用 | 用户队列上的事件路径没有验证【未知】 |

**用户在设备侧不能做的**：没有 AQL，所以没有 barrier-AND/OR 包；SDMA 不能 launch kernel；没有"等多个地址"的单包（只有 AQL 版有）。条件执行只有 COND_EXE（相等比较）和 POLL（阻塞等待），**没有分支、循环、间接跳转**【源码】。

## 3. 内存序与一致性

### 3.1 字段

- gfx1250 的 COPY_LINEAR DW2 是 `dst_scope[18:19]`、`dst_temporal_hint[20:22]`、`src_scope[26:27]`、`src_temporal_hint[28:30]`【源码】ROCr `sdma_registers.h:86-125`。
- 7.1 内核头里同样的位叫 `cache_policy`。Zero 写的 `3<<18 | 3<<26`（注释为 BYPASS）在 gfx1250 上就是 **dst/src scope = SYS**，和 ROCr 一致【源码】。
- WAIT/SIGNAL 包的 wait、signal 各有自己的 scope【源码】。
- ROCr 在 gfx12.5 上选 `BlitSdmaV6 = BlitSdma<useGCR=false, scopeFields=true>`【源码】`amd_gpu_agent.cpp:999`、`amd_blit_sdma.h:690`：**拷贝前后不再包 GCR 失效/回写，靠每个包的 scope 字段**。
- FENCE 有 mtype/sys/snp/l2_policy/llc_policy/cpv 字段；POLL 有 cache_policy/cpv【源码】。

### 3.2 各条路径（MI455X 上实测或已知的语义）

| 路径 | 做法 | 依据 |
| --- | --- | --- |
| CU → SDMA（数据已写好，SDMA 可读） | CU 先 system-scope release（`__builtin_amdgcn_fence(release)` 或 `__threadfence_system`），再写 wptr、doorbell；或写一个 flag 让已投递的 POLL / WAIT 放行 | 【源码】Zero `release_to_engines`；【实验】CU 写 flag 到引擎放行 ~1.2 µs |
| SDMA → 本卡 CU（拷贝完成，CU 可读） | 拷贝后接 FENCE / signal（SYS scope、CPV），CU system-scope acquire 读到 flag 后读数据 | 【既有】`sdma_smoke order`；【实验】bwcheck：CU 看到 FENCE 时数据逐字正确 |
| SDMA → 远端 CU | 写远端数据，再 FENCE/signal 到远端 flag，远端 CU acquire | 【既有】Zero EP/collective 在用；【实验】pingpong、mcastbw 校验通过 |
| SDMA → 远端 SDMA（无 CU） | A 写数据 + 信号到 B 本地内存，B 预投递的 POLL 放行后继续 | 【实验】pingpong：往返 12–14 µs（单程 ~6–7 µs） |
| SDMA 完成 → GEMM tile | GEMM 在 tile 边界读 SDMA 写的 flag（system acquire） | 【既有】collective GEMM 的消费侧 |
| GEMM tile → SDMA | GEMM 每个 tile 写完后 release + 原子加 tile 计数；SDMA 预投递 `POLL(counter ≥/== n)` → COPY | 【源码】Zero collective GEMM 已这样做（见 [02](02-current-runtime-audit.md)） |

### 3.3 完成语义（关键实验结论）

- **拷贝后面紧跟的 TIMESTAMP 等于拷贝完成时间**：GiB 级拷贝的 TIMESTAMP 与 CU 观察到 FENCE 的时间只差 2–15 µs【实验 bwcheck】，可以用 TIMESTAMP 做引擎侧计时。
- **远端写之后的任何同步包都要先等写确认**：在 4 KiB 远端拷贝后面加 FENCE、signal 甚至已满足的 POLL，单包代价都从 0.08 µs 变成 ~4.5–5 µs（本卡 ~1.3–1.6 µs）。signal 用 DEV scope 也一样【实验 E02 rate】。这和 Zero 注释"远端 FENCE 占引擎一个往返 (~4 µs)"一致【源码】`packets.cuh:48`。这段时间引擎被占住，但多引擎可以并行（16 队列 ×16）。
- 【未知】FENCE/signal 等的是"写进对端 L2/HBM"还是"写进 fabric"，以及能否只等某一个目的。

## 4. 代价模型（单位：µs；本卡/对端）

| 项 | 值 | 依据 |
| --- | --- | --- |
| CU 写 doorbell → 引擎执行第一包 | 3.0（ring 在显存）/ 3.3（ring 在主存） | 【实验】post / rtt |
| CU 投递 + 引擎 FENCE + CU 看到（单 kernel 内往返） | 4.5–5.1 | 【实验】rtt |
| 主机投递（主存 ring + 主机 doorbell）→ 主机看到 FENCE | 1.4–1.8（最终一轮中位 1.54） | 【实验】post |
| 只写 wptr、不敲 doorbell | 0.2–0.97 **秒**后才执行，**不可用** | 【实验】post |
| 一个 kernel 里连发 64 次（每次一个 doorbell） | ~1.3 / 次（CU 侧串行开销） | 【实验】rtt |
| 引擎每包固定开销：COPY_LINEAR / TIMESTAMP / NOP | 0.08 / 0.31 / 0.17 | 【实验】gran / post |
| 每引擎小包速率 | ~12.5 M 包/s，随引擎数线性增长（16 引擎 ~190 M/s @1 KiB） | 【实验】rate |
| 远端拷贝 + 同步包 | ~4.5–5 / 条 | 【实验】rate |
| POLL 放行（本卡 flag / 远端 flag） | 1.2–1.7 / 6–8 | 【实验】poll / hol |
| SDMA↔SDMA 跨卡往返（无 CU） | 12–14 | 【实验】pingpong |
| flag 写入 → `hipStreamWaitValue64` 门控的 kernel 开始（CU 写 / SDMA 写） | 1.26 / 2.2–2.3 | 【实验】streamwait |
| 4–6 个队列阻塞在 POLL 时，其他引擎 4 MiB 拷贝 | 6.5–8 → 10–11（与 interval 无关） | 【实验】hol_pollcost（初步） |
| 本卡拷贝带宽上限 | ~1.10 TB/s（单引擎即满） | 【实验】bwcheck |
| 出卡带宽上限（1 或 3 个 peer） | ~1.62–1.64 TB/s（单引擎即满） | 【实验】bwcheck / bw |
| 入卡（两卡同时写一卡） | 各 ~825，合计 ~1.65 TB/s | 【实验】coexist |
| 双向（0↔1 同时） | 每方向 ~1.49 TB/s | 【实验】coexist |
| 本卡拷贝 + 出卡同时 | 合计 ~1.65 TB/s | 【实验】coexist |
| 4 卡 all-to-all（每卡 3 引擎） | 每卡出 ~1.53 TB/s | 【实验】coexist |
| 队列创建 / 销毁 | ~7000 / ~4400 | 【实验】qcost |

【既有】对照：DESIGN.md 记录本卡拷贝 ~920 GB/s、push 3 peer ~1410 GB/s（每链路 ~470）。本研究在 GiB 级、交替缓冲、逐字校验的条件下测得更高，且与 peer 数无关。差异的原因【未知】：可能是驱动或固件更新，也可能是测法不同（旧数据含 post/join 开销和 Zero 内部拆分）。在 [08](08-research-opportunities.md) 列为待核对项。

### 4.1 上限归属

【假设】从三组数据看，整卡 SDMA 有一个 ~1.65 TB/s 的共享写出（或 fabric 端口）上限：

- 本卡拷贝和出卡拷贝同时跑，合计 ~1.65 TB/s；
- multicast 只读一份源、写 3 份，交付带宽也是 ~1.56 TB/s，所以不是读侧上限；
- 入卡方向也是 ~1.65 TB/s。

本卡拷贝单独只有 1.10 TB/s，原因【未知】，可能和同一 HBM 读写交替有关。

## 5. SDMA 与 CU / GEMM 的竞争

- SDMA 拷贝本身不占 CU：payload 搬运由引擎完成。但"整个通信操作不占 CU"不成立：
  - 投递要一个 CU kernel 或主机线程（每次 ~3–5 µs 的固定延迟，或者用预投递 POLL 来摊掉）；
  - reduce 必须在 CU 上做（SDMA 没有算术，只有原子）；
  - 完成检测需要 CU 或主机去读 flag（Zero 的 join kernel 会自旋）。
- GEMM（hipBLASLt）与 SDMA 满载并发时的 GEMM 时间变化【实验 E05】：
  - BF16 8192³ / 4096×7168×2048 / 16384×2048×7168：−1.9% 到 +1.5%；
  - FP8 同形状：−0.6% 到 +3.2%（最大值出现在 16384×2048×7168，本卡 1 引擎或 12 引擎推 3 peer）；
  - 两轮独立运行合并；单轮噪声约 ±2%；
  - 同期 SDMA 跑到 1.07–1.63 TB/s。
- 对照组（CU blit 拷贝和 GEMM 并发）几乎不变慢，但**没有测到拷贝在 GEMM 期间的实际吞吐，很可能是 GEMM 占满 CU、拷贝 kernel 没有真正并发**，这组结论不成立，记为【未知】。
- 【既有】AG-GEMM 64 MiB：RCCL 使 GEMM 慢 20.8%，Zero（SDMA）慢 1.1%；GEMM-RS 的 reduce kernel 使 GEMM 慢 15.5%。
- 【未知】TDM（Tensor Data Mover）与 SDMA 共享哪些路径；xGMI 和 HBM 的争用细节（只测到上面的整卡上限）。

## 6. 能力矩阵（回答 Phase 1 关键问题）

| 问题 | 结论 | 依据 |
| --- | --- | --- |
| SDMA 能等待 CU 写的 flag 吗 | 能：POLL_REGMEM（32 位）、POLL_MEM_64B、WAIT/SIGNAL 拷贝的 wait 段；本卡 ~1.2 µs 放行 | 【实验】 |
| SDMA 能发完成信号吗 | 能：FENCE、FENCE_64B、ATOMIC、WAIT/SIGNAL 的 signal 段；跟在远端写后 ~4.5 µs/个 | 【实验】 |
| 能预先提交一串有依赖的操作吗 | 能：POLL → COPY → FENCE 预投递，队列按序执行；Zero collective GEMM 已在用 | 【源码】【实验】 |
| SDMA 完成能否不经 CU 自旋就放行一个未修改的 kernel | 能：`hipStreamWaitValue64(≥)` 由 CP 等待，SDMA 写 flag 后 ~2.2 µs 内 kernel 开始（CU 写后 ~1.26 µs）；多 stream 并发等待和 graph capture【未知】 | 【实验】streamwait |
| 能不依赖 CU 持续推进吗 | 能：预投递的序列由 flag 驱动，跨卡 SDMA↔SDMA 链无 CU 也能跑（pingpong 200 轮） | 【实验】 |
| 能条件/间接执行吗 | COND_EXE（相等比较跳过 N DW）、INDIRECT IB、间接地址拷贝；没有分支、循环、多地址等待 | 【实验】【源码】 |
| 能减少 CU 投递吗 | 能：预投递（启动前写好，flag 放行）、IB 重放、主机投递；只写 wptr 不可用 | 【实验】 |
| 队列等于引擎吗 | 不等于：6 队列/引擎分时；单引擎即可满带宽；位图跨进程共享 | 【源码】【实验】 |
| 能显式绑定引擎吗 | 能：`HSA_QUEUE_SDMA_BY_ENG_ID`，满了返回 ENOMEM | 【源码】【实验】 |
| 同引擎队列会互相阻塞吗 | 隔离实验里轮询不阻塞（被测队列晚 20 µs 敲 doorbell）；真实 AG/A2A 里收发队列共用引擎时每次调用多 ~2.7 ms；带宽平分；4–6 个阻塞队列使全卡并发拷贝慢 ~1.5×（初步） | 【实验】E04、E12；2.7 ms 和全局代价的机制【未知】 |
| 优先级 / 抢占可控吗 | 不可控：只有固定 quantum；priority 参数是否生效【未知】 | 【源码】 |
| POLL 超时语义 | `retry=0xfff` 时等了 >2 ms 仍未超时；超时后的行为【未知】 | 【实验】 |
| TRAP / 中断能否用作用户队列完成事件 | 【未知】 | — |
| 和 ROCr SDMA 共存 | 同一进程互斥（先到先得）；需要 `HSA_ENABLE_SDMA=0` 或统一 thunk | 【实验】 |
