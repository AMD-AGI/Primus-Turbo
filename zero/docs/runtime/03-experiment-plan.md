# 03 · 实验计划

## 工具

所有实验都在 `zero/benchmark/runtime/` 下，没有 torch 依赖（E05 除外）：

| 文件 | 内容 |
| --- | --- |
| `sdma_probe.cu` | 独立 hsakmt 程序：自建 `SDMA_BY_ENG_ID` 队列（ring 可放显存或主存），主机构建 packet 程序，kernel 拷进 ring 并敲 doorbell（或主机投递），用引擎自己的 `TIMESTAMP_GET_GLOBAL` 计时。每条结果一行 `RESULT {json}` |
| `gemm_interference.py` | E05：torch GEMM（hipBLASLt BF16 / FP8 `_scaled_mm`）单跑与并发拷贝负载（`sdma_probe load` 子进程，或本进程 blit kernel 拷贝）时的耗时 |
| `run_first_batch.sh` | 一键跑全部阶段，日志写到 `<out>/<stage>.log`，汇总为 `results.jsonl` |

构建与运行（容器内、`zero/` 目录下）：

```bash
benchmark/runtime/run_first_batch.sh /tmp/rt_out            # 全部（不含 newpkt）
benchmark/runtime/run_first_batch.sh /tmp/rt_out newpkt     # 未验证的新 packet，节点空闲时跑
```

计时方法：

- `TIMESTAMP_GET_GLOBAL` 与 CU `wall_clock64()` 同源（calib：速率比 1.000001）。"CU 时刻 → 引擎时刻"可以直接相减，例如 doorbell → 第一包、CU 写 flag → POLL 放行。
- 带宽用"拷贝前 TS → 拷贝后 TS"计算。bwcheck 用 CU 观察到 FENCE 的时刻交叉验证，并逐字校验目的数据，缓冲为 GiB 级、两组交替，以排除缓存影响。

约束：默认 `HSA_ENABLE_SDMA=0`（E06 专门测其他取值）；每条命令有 timeout；不改 GEMM kernel；不碰其他进程。

## 实验清单

| 编号 | 问题 | 方法（`sdma_probe` 子命令） | 判据 |
| --- | --- | --- | --- |
| E01 引擎/队列映射 | 引擎是否同质？队列数和引擎数哪个决定带宽？同引擎多队列是并行还是分时？ | `bw`：16 个引擎逐个测；N 队列 N 引擎（N=1…16）；同引擎 2/3/4/6 队列；本卡、1 peer、3 peer；`bwcheck` 交叉验证；`qcost` 测创建/销毁 | 聚合带宽与单队列带宽 |
| E02 粒度 | 每包固定开销？多大消息达上限？小消息靠多引擎能否补回？同步包的代价？ | `gran`：64 B–64 MiB；`rate`：1–64 KiB × 1/4/16 队列 × 包类型（linear、ws、w、s、s_dev、w_dev、fence、fence_remote、poll） | µs/包，消息/s |
| E03 投递机制 | 主机投递、设备投递、批量、只写 wptr、ring 位置 | `post`、`rtt`：doorbell → TS；单 kernel 内往返；64 包一次投递 vs 64 次 doorbell；只写 wptr；主机 ring + 主机 doorbell | 延迟、CU 侧开销 |
| E04 依赖驱动 | 能否在 CU flag 上等？放行延迟？会不会队首阻塞？预投递 wait-copy-signal？跨卡无 CU？条件执行？ | `poll`（interval 1–4096，flag 显存 cached/uncached）；`hol`（1/4 个轮询者，flag 本卡/对端，同引擎/同 XCC/跨 XCC）；`newpkt ws/wsind/ib/mcast/ts64`；`condexe`；`pingpong`（SDMA↔SDMA，fence vs ws，flag 读端/写端）；`hol` 的阻塞代价扫描（1–6 个轮询者 × interval 16–65535）；`streamwait`（`hipStreamWaitValue64` 门控 kernel，flag 由 CU 或 SDMA 写） | 放行延迟、是否阻塞、功能正确 |
| E05 GEMM 干扰 | SDMA 满载时 GEMM 慢多少？BF16 与 FP8？与 CU 拷贝对照 | `gemm_interference.py`：3 种形状 × 2 种 dtype × 8 种负载 | GEMM 中位时间变化 |
| E06 共存 | 队列容量；ROCr SDMA 与本 Runtime；多进程；双向、入卡、all-to-all；本卡与出卡混合 | `qcap`（`HSA_ENABLE_SDMA` 0/1 × 预热 0/1/2）；多个 `load` 进程同时跑 3 s | 能否建队列、带宽分配 |
| E07 生命周期 | ring 回绕、跨 ring 末尾的包、异常退出后的回收 | `wrap`（400 次投递约绕 4 圈，校验 64 MiB）；newpkt 程序卡死后 `_Exit` 对后续运行的影响，以及 dmesg | 数据正确、无 fault |

## 未做与待做

| 项 | 原因 | 计划 |
| --- | --- | --- |
| E05 CU 拷贝对照的有效性 | 没有测到 GEMM 期间 CU 拷贝的实际吞吐（可能根本没并发） | 在拷贝 kernel 里记录时间窗，或用 rocprofv3 trace 确认重叠 |
| E05 "整个操作不占 CU" | 本轮只测 payload（独立进程投递） | 用真实 Zero AG-GEMM / GEMM-RS，按"仅投递 kernel"和"投递 + join + reduce"分别计 CU 时间 |
| POLL 超时语义 | 故意让 retry 耗尽可能让队列进入异常状态 | 在空闲节点、单独进程里测 retry=1、interval 很大的情况 |
| 2.8 ms 同引擎卡顿复现 | 已由 E12 在真实 AG/A2A 上复现（`queue_limit.py`） | 机制见下面的 E12 后续 |
| E06 RCCL 与 Zero 并发 | 时间限制 | `torch.distributed` all_reduce 与 sdma_probe load 并发，看双方带宽 |
| E07 epoch 回绕、rank 偏斜、init/destroy 竞争 | 需要接到 Zero 真实算子 | 统一 Runtime 原型阶段做（[09](09-implementation-roadmap.md)） |
| 优先级参数是否生效 | — | 同引擎两个队列分别用 NORMAL / MAXIMUM，比较带宽份额 |
| TDM 与 SDMA 争用 | 需要 TDM kernel | 接到 gfx1250 GEMM 的 TDM 路径后测 |

## 第二批（由第一批结果和架构设计引出）

这些实验决定 [06](06-proposed-runtime.md) 里几个默认值和规则，按优先级排列。E08–E18 和 R1–R3 都已完成，结果见 [04](04-experiment-results.md)。仍然未知的是：

- 为什么某个进程占满 16 个活跃队列时，同卡其他进程新投递的队列也要等轮转（R1 双进程只查清了现象）；
- 整卡周期性停顿（R6）由哪个 SMU 功能引起，以及为什么 ZeroEP 训练步碰到它的比例高于 DeepEP。R4 的启动延迟【推断】是同一个现象；
- EP 与 collective 真正并发时，为什么会出现快、慢两种稳态（R5）；
- E14 里 FENCE 信号紧排更快的原因；
- 一个驻留 wave 让 GEMM 8192³ 慢 10% 的机制（R7【推断】是每个 XCD 内的 wave 量化），以及 RCCL 与 Zero 放在同一进程里跑时的挂卡原因。
- CP join 的两个版本：每个队列一个 CP 等待时 GEMM 是 91%，队列 0 汇总后只有一个等待时只有 86%，原因不清楚（R8 排除了 POLL 间隔和 done 放在哪里）。
- SDMA 用户队列加上进程退出时的 MES 挂卡（R7、R8 共三次，其中一次之后同一张卡反复 reset，要重启机器才恢复）。

| 编号 | 问题 | 方法 | 决定什么 |
| --- | --- | --- | --- |
| E08 同引擎上的远端同步 | 远端写后的同步包要 ~4.5 µs。同一引擎上的另一个队列能否在这段时间里执行？ | `rate fence_remote`：2/4 个队列放在同一引擎，对比放在不同引擎 | 信号密集的队列是否需要独占引擎 |
| E09 阻塞队列的全局代价 | 4–6 个阻塞队列使其他引擎慢 ~1.5×（初步）。规律是否稳定？与阻塞队列分布在几个引擎上有没有关系？WAIT-SIGNAL 阻塞是否一样？ | `hol` 改为 256 MiB 拷贝测带宽；阻塞队列 0–16 个，集中在 1 个引擎或分散到 16 个引擎；POLL 与 WAIT-SIGNAL 两种 | 每卡阻塞队列预算的默认值；计划里"预投递等待"的上限 |
| E10 分块流水模型 | 每块一个远端信号时，块大小 × 队列数 × 引擎数对有效带宽的影响是否符合 [06](06-proposed-runtime.md) §8 的模型 | 新子命令：总量 64–512 MiB，块 64 KiB–16 MiB，每块 COPY + FENCE（对端），1/2/4/8/16 个队列 | 计划构建时选择块大小和队列数的规则 |
| E11 IB 重放投递 | 一个 INDIRECT 包执行预构建的 N 包计划，相比 CU 写 N 包，投递开销和首包延迟差多少？IB 能否重复执行（plan 复用）？ | `post` 扩展：N = 16–4096，IB 放显存；同一 IB 连续投递 100 次，数据校验 | 静态计划用 IB 还是直接写 ring |
| E12 真实 collective 上的 2.8 ms | 隔离实验未复现 | **已完成**：`queue_limit.py` 关掉断言跑 `num_queues` 4/8/9/12/16，结果见 [04](04-experiment-results.md) E12。卡顿复现，收发引擎分组保留 | 是否保留 `num_queues ≤ 8` 和收发引擎分组：保留 |
| E12 后续 | 2.7 ms 的机制；收发不相交时的 2–13 ms 偶发长尾 | 单进程复现：同一引擎上一个 POLL 队列和一个拷贝队列，改变两者 doorbell 的先后（同时 / 拷贝晚 0.5–20 µs / 拷贝先），扫 POLL 的 interval 和 retry；长尾用更长的 GPU sleep 区分主机与设备侧 | 有没有不依赖引擎分组的规避方法。单进程同引擎没有复现，于是改做下面的 R1–R3 |
| R1 活跃队列数 | 卡顿是否由同时活跃的队列数决定 | `blockcost`：1 个拷贝加 14–31 个阻塞队列（POLL / WAIT-SIGNAL）；16、17、32 个拷贝队列；两个进程同时运行：一个用 `hold` 挂 1–16 个阻塞队列，另一个跑 1 个拷贝加 0–15 个阻塞队列 | Registry 的预算是什么 |
| R2 不经过 torch 的长尾 | 4/8 队列的长尾是否是硬件或驱动本身的行为 | `blockcost` 8+8、4+4 各 3000 次；`xpair` 2000 次；同时用 `amd-smi event` 记录 KFD 事件 | 长尾要在哪一层查 |
| R3 收发共用引擎 | 总数不超过 16 时，收发共用引擎是否还会卡 | `queue_limit.py --recv-first-engine`：nq 8 / 4 时 recv 与 send 共用或不共用引擎，nq 9 作为对照 | 是否保留按收发分引擎 |
| R4 长尾的来源 | 4/8 队列下真实算子的长尾来自主机、rank 偏差还是设备 | `queue_limit.py` 记录每个 rank 的时间和提交时刻；换 gloo barrier、缩短 sleep、计时前预热；`sdma_probe idle`：SDMA 闲置 0.1–200 ms 后投递，闲置期间整卡空闲或 CU 自旋 | 训练步要不要看尾延迟；Runtime 是否需要防闲置 |
| R6 训练步与长尾 | lane 修正在训练步上的收益；训练步长尾从哪来 | `bench_moe_ep.py` 比较原始基线、P2、lanes；`--print-steps` 加 torch.profiler 定位长尾步；`stall_probe.hip` 在没有通信时测整卡停顿；固定 FCLK、SCLK 档位对照 | 训练步怎么评估；长尾算不算 Runtime 的问题 |
| R7 collective 与计算同时跑 | RCCL 和 Zero 的 AG/RS/A2A 与 GEMM、add 同时跑时各自的速度；双方变慢的原因 | `collective_compute_overlap.py`（8 种 collective × 3 种计算，加数据量扫描）；torch.profiler 看投递、join 的排队；`overlap_phases.py` 分阶段跑，`gpu_metrics.py` 采样频率和功耗；对照组：一个驻留 wave（无流量）、纯 SDMA 流量（ROCr peer 拷贝，无 CU kernel） | 整个算子的 CU 占用能拿回多少（join、投递换成 CP 侧）；重叠收益怎么评估 |
| R8 CP join | join 换成 CP 等待能拿回 R7 的约 10% 吗，每次调用的代价是多少 | `cp_wait_probe.py`：CP 等待接受的内存、每个等待的代价、GEMM 旁边挂一个等待；`overlap_phases.py` 比较 join kernel、每队列一个 CP 等待、一个 CP 等待（以及 POLL 间隔、done 位置两个变体），交替跑；bench_zero_collectives 测单独跑的延迟；EP 训练步打开变量 | 是否采用、默认开关 |
| R5 lane 修正的验证 | EP 改回 16 个队列能否回到基线；EP 与 collective 在不同 stream 上同时跑时，lane 能否避免活跃队列超过 16 的代价 | `bench_zero_ep_dispatch.py --queues 8 16`，P2 与 lanes 两个构建对比；`ep_collective_overlap.py`：EP 一层的 dispatch + wait + combine 与 64 MiB `zero_all_gather` 同时跑，对比各自单独跑，覆盖 P2、P2 加 EP 16 个队列、lanes 默认、拆成两个 lane（8 + 8、12 + 4） | lane 的默认配置 |
| E13 完整算子的 CU 成本 | E05 只测了 payload | 见上表"整个操作不占 CU"，加上有效的 CU 拷贝对照；探针 `op_cu_cost.py`（torch.profiler kernel trace，`run_second_batch.sh e13`） | 第 [08](08-research-opportunities.md) 节"减少稳态 CU 占用"能拿多少 |
| E14 原子信号分散 | 16 个队列的原子 signal 打在相邻字上只有 1.22 M/s | `rate s` 改为每队列一条 cache line | signal 池的布局（每个 signal 独占 cache line 还是可以紧排） |
| E15 SDMA→SDMA 链的数据正确性与 acquire | pingpong 没有校验数据；AG-GEMM 消费侧缺 acquire | pingpong 加数据校验；AG-GEMM 去掉 / 加上 acquire 的压力测试（多 epoch，随机延迟） | 内存序模型里"SDMA→SDMA"和"SDMA→GEMM"两条边的规则 |
| E16 POLL 超时与 watchdog | retry 0xfff 时 >2 ms 不返回；超时后的行为未知 | 单独进程：retry 1–16、interval 大；超时后看包是否继续执行、队列是否可用 | 调试 watchdog 能否依赖硬件超时 |
| E17 WS 等待的比较函数 | WS 包的 wait 段只验证过相等比较 | `newpkt ws` 改用 `≥`、`<` 等函数，flag 越过目标值后再置位 | WS 能否承载 `≥` 语义的 signal |
| E18 ATOMIC / FENCE / POLL 的内存字段 | Zero 的编码照 amdgpu 7.1 头（cache_policy + CPV）；ROCr 在 gfx12.5 上（BlitSdmaV6，scopeFields）写 scope 字段、不写 CPV，位置部分重合。按 ROCr 的布局，ATOMIC 的 "CPV" 位 24 是 temporal hint，Zero 的 ATOMIC 已经是 scope = SYS；FENCE 的 cpv 位 28 也是 temporal hint；POLL 的 scope 在 DW5，Zero 没写 | `enc`：每种包四个变体（zero / rocr / cpv / none），显存 cached 与 uncached；ATOMIC、FENCE 由 SCOPE_SYS 和 SCOPE_DEV 两种 CU 读者检查可见性和延迟；8 个队列对同一字做 ATOMIC，检查总和；POLL 由 SCOPE_SYS 或普通 store 放行。本卡（S、W 引擎）与对端 | 原计划的"`put_atomic_add64` 设置 CPV"做不做；FENCE、POLL 是否改成 ROCr 的编码 |
