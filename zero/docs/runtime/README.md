# Zero Runtime for MI455X · 架构探索

这是一个研究目录，目标是为 ZeroEP、ZeroMoE、ZeroCollectiveGEMM、ZeroAttention 设计一个统一、低开销、可组合、由 SDMA 驱动的通信 Runtime。只考虑 MI455X（gfx1250），不重新实现 RCCL。本阶段只做研究，不改生产代码。基线是 `refactor/zero-subproject` 09661555，工作分支是 `research/zero-runtime-gfx1250`。

## 结论摘要

1. **一个 SDMA 引擎就能跑满整卡带宽**（本卡 ~1.10 TB/s、出卡 ~1.62 TB/s）。所有引擎、所有进程、本卡和出卡流量共享 ~1.65 TB/s 的上限。多引擎提供的是包处理能力（每引擎 ~12.5 M 包/s，线性叠加）和互相独立的 FIFO，不是带宽。
2. **同步包是细粒度通信的一阶成本**：远端写后的每个 FENCE/signal/POLL 要 ~4.5–5 µs。信号必须按批，块大小和队列数要按代价模型联合选择。
3. **依赖驱动执行在硬件上可行**。POLL、WAIT-SIGNAL 拷贝、COND_EXE、INDIRECT IB、间接地址拷贝都能在用户队列上工作；预投递的 SDMA 链跨卡推进不需要 CU。边界：
   - 没有分支、循环、多地址等待；
   - POLL 没有可用的超时；
   - **一个进程同时最多 16 个活跃队列**（R1、R3）：
     - 活跃指有没执行完的包，阻塞在 POLL / WAIT-SIGNAL 上的也算；
     - 超出时多出的队列要等约 2.57 ms 的轮转，E12 在真实 AG/A2A 上的卡顿就是这个原因；
     - 不超过 16 时，收发是否共用引擎对中位数没有影响（R3）；
     - 上限不按卡算（两个进程合计 24 个没有延迟），但某个进程占满 16 个时，同卡其他进程新投递的队列也要等这次轮转（R1 双进程）；
   - SDMA 闲置约 20–50 ms、期间 CU 在忙时，下一次投递偶尔要过 1–13 ms 才开始执行（每次约 0.3–2%）。4/8 队列下真实 AG/A2A 的长尾就是这个，与主机无关（R4）；
   - 每张卡在干活时都有周期性的整卡停顿：空闲时 4–9 ms，有负载时 10–22 ms，同时让同一 hive 的其他卡停约 1 ms。没有 SDMA、没有通信时也存在，固定 FCLK、SCLK 档位也消除不了（R6）。训练步的长尾就是它，R4 的启动延迟【推断】也是它；
   - 阻塞本身没有全局代价（E09，0–12 个阻塞队列）。
4. **反方向也不需要 CU 自旋**：`hipStreamWaitValue64` 可以在 SDMA 写 flag 后 ~2.2 µs 内放行一个未修改的 kernel。这为"GEMM 零修改的 chunk 级重叠"提供了依据。
5. **SDMA 对 GEMM 的干扰取决于 GEMM 是否卡在功耗上限**：
   - 短时的 GEMM（约 20 ms，还在 boost 频率）上，SDMA payload 的干扰在噪声到 ~3% 之间（E05）；
   - 持续跑的 GEMM 一直卡在 2500 W 的 PPT 上限，SDMA 流量本身就让 GEMM 8192³ 慢 9–10%，一半是降频（R7）；
   - "整个通信操作不占 CU"不成立：投递、reduce、消费端等待仍然需要 CU 或 CP。Zero 的 join 在整个传输期间驻留一个 wave，这一个 wave 就让持续跑的 GEMM 再慢约 10%；投递 kernel 在 GEMM 旁边要排队等 CU 槽位，传输本身也变慢，每 rank 16–64 MiB 时 Zero sym 只有单独跑的 41–61%（R7）；
   - 与 RCCL 相比仍然好得多：64 MiB 时 Zero sym 让 GEMM 保持 92–97.5%，RCCL 让它降到 56–72%（R7）。
   - 把 join 换成 CP 等待（`GPU_STREAMOPS_CP_WAIT=1`，默认关闭）只拿回一半：在每 rank 1024 MiB 的 Zero AG 旁边，持续跑的 GEMM 从 82% 到 86%。代价是单独跑时每次调用多约 5 µs（R8）。
6. **现有 Zero 已经实现了 tile 级依赖驱动传输**（collective GEMM）。它的问题是：
   - 9 个手写 doorbell 位点、两套 ring 约定、五种完成信号；
   - 没有资源仲裁；
   - 契约隐患：相等比较的 POLL、缺失的 acquire、无 barrier 的销毁。
7. **推荐方案 B**：统一 Runtime 管理资源（独占的队列组 lane / context），以静态计划为主，EP 保留设备侧动态投递。**不推荐全局动态调度器**：它最主要的收益来源（跨引擎带宽均衡）在这块硬件上不存在，反而会增加延迟、占用 CU，并破坏预投递链。
   - Runtime 的定位是 SDMA 传输底座加统一的同步约定，不是通信库（06 §1）。
   - 它对外有三个入口：设备侧写包、静态计划、GEMM 钩子与 CP 等待。collective、collective GEMM、EP、MoE 都通过这三个入口复用它（07）。
8. **统一 Runtime 的性能收益目前没有被证明**。它在正确性和组合性上的收益是明确的：
   - 消费侧缺失的 acquire 会读到旧数据（E15）；
   - 组合使用时活跃队列会超过 16。EP 与 64 MiB all-gather 在两个 stream 上同时跑时，32 个活跃队列比先后跑慢 33%；改成一个 16 队列的 lane 后，只比先后跑多 3%（R5）。

   性能项（IB 重放、去掉 EP 忙等、chunk 级外部 GEMM 重叠、把 join 换成 CP 等待）要在真实训练步里测量。去掉每次投递的 done FENCE（P3a）已经测过：单算子和 EP 训练步都没有变化（09 P3）。CP join 只有算子级收益：collective GEMM 没有端到端训练脚本，EP 训练步不经过这个 join（R8）。

## 文档

| 文档 | 内容 |
| --- | --- |
| [01-mi455x-hardware.md](01-mi455x-hardware.md) | 硬件机制：引擎/队列、packet 能力、内存序、代价模型、能力矩阵 |
| [02-current-runtime-audit.md](02-current-runtime-audit.md) | 现有 Zero 的 9 个算子调用链、资源、技术债核实、对统一 Runtime 的启示 |
| [03-experiment-plan.md](03-experiment-plan.md) | 实验工具、E01–E07、第二批 E08–E18 与 R1–R8（都已完成） |
| [04-experiment-results.md](04-experiment-results.md) | 实验结果与结论，与既有数据的差异 |
| [05-architecture-options.md](05-architecture-options.md) | A / B / C 三种架构的比较与选择依据 |
| [06-proposed-runtime.md](06-proposed-runtime.md) | 推荐设计：分层、队列/引擎归属、API 草案、内存序、依赖与推进、内存管理、代价模型、风险 |
| [07-application-mapping.md](07-application-mapping.md) | ZeroEP、Collective GEMM、ZeroMoE 三个场景的推演 |
| [08-research-opportunities.md](08-research-opportunities.md) | Phase 6 问题的回答，10 个候选方向（假设、证据、实验、收益、边界、风险） |
| [09-implementation-roadmap.md](09-implementation-roadmap.md) | P0–P4 分阶段路线与退出条件 |

## 证据等级

文中每条结论都带标记：

- 【源码】驱动、ROCr 或 Zero 源码中写明的事实；
- 【实验】本研究在 4×MI455X 上测得；
- 【既有】已有文档中的测量；
- 【假设】由上面推出、尚未验证；
- 【未知】没有依据，不假设硬件支持。

## 复现

实验代码在 `zero/benchmark/runtime/`：

| 文件 | 内容 |
| --- | --- |
| `sdma_probe.cu` | 独立的 hsakmt 微基准，覆盖 E01–E04、E06、E07 和 streamwait |
| `gemm_interference.py` | E05 |
| `queue_limit.py` | E12、R3（需要已构建的 `primus_zero`，4 卡 torchrun） |
| `op_cu_cost.py` | E13（4 卡 torchrun，torch.profiler） |
| `run_first_batch.sh` | 一键运行第一批 |
| `run_second_batch.sh` | 第二批 E08–E18 |
| `run_queue_research.sh` | R1–R4 |
| `ep_collective_overlap.py` | R5：EP 与 all-gather 同时跑（4 卡 torchrun） |
| `stall_probe.hip` | R6：没有通信时测整卡停顿（每卡一个进程） |
| `collective_compute_overlap.py` | R7：RCCL / Zero collective 与 GEMM、add 同时跑（4 卡 torchrun） |
| `overlap_phases.py` | R7：GEMM 与各种负载分阶段同时跑，配合 `gpu_metrics.py` 归因 |
| `gpu_metrics.py` | R7：在主机上读 amdgpu gpu_metrics（各 XCD 频率、功耗、PPT 驻留） |
| `cp_wait_probe.py` | R8：`hipStreamWaitValue32` 在 CP 上等待时接受哪种内存、每个等待的代价、GEMM 旁边挂一个等待的影响（单卡） |
| `summarize.py` | 生成 04 中第一批的表格 |

原始日志、环境信息和每条命令在 `zero/benchmark/runtime/results/mi455x-20261213/`（第一批、E12）、`results/mi455x-20261214/`（第二批、R1–R4）和 `results/mi455x-20261215/`（R5–R8）。

```bash
# in the container, from zero/
HSA_ENABLE_SDMA=0 benchmark/runtime/run_first_batch.sh /tmp/rt_out
python3 benchmark/runtime/summarize.py /tmp/rt_out/results.jsonl
```

环境：4×MI455X，SDMA 固件 36150，amdgpu 7.2.4，HIP 7.18，内核 7.0.0-38。结论只覆盖这一组版本和单节点 4 卡。
