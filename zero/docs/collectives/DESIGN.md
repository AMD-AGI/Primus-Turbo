# Zero* 独立 collective（ZeroAllGather / ZeroReduceScatter / ZeroAllReduce / ZeroAll2All）设计说明

`zero_all_gather`、`zero_reduce_scatter`、`zero_all_reduce`、`zero_all_to_all`（等长切分）：不带 GEMM 的 collective，数据只由 SDMA copy engine 搬运，SDMA 包由 GPU kernel 写进用户态队列并敲 doorbell。reduce-scatter 的加法由一个只读写本卡内存的 CU kernel 做。和融合算子（`collective_gemm.py`）共用 workspace、pusher、epoch，可以在一个 group 上混着调用。

## 0. 硬件事实（决定了下面的选择）

4 × MI455X，全互联 XGMI，容器 `rccl-test`，`agent/tmp/sdma_probe.py` / `sdma_concurrency.py`，每 rank 64 MiB，µs 取各 rank 最大值的中位数：

| 路径 | 速率 | 说明 |
|---|---|---|
| SDMA 本卡拷贝 | ~920 GB/s（128 MiB 时 ~1000） | 1、2、4、8、16 个队列 / 引擎都一样：是整卡共用的上限，不是单引擎上限。COPY_LINEAR 的 cache policy（16 种组合）没有影响 |
| SDMA push（本卡读，写 3 个 peer） | ~1410 GB/s 出 | 每条链路 ~470 GB/s；队列数 ≥ 3（每 peer 一个）就饱和 |
| SDMA pull（读 3 个 peer，写本卡） | ~950 GB/s 进 | 比 push 慢 1.48× |
| pull 3×64 + 本卡 64 并发 | 246.5（pull 单独 211.2） | 本卡写入合计 ~1.1 TB/s：pull 和本卡拷贝共用同一个上限 |
| push 3×64 + 本卡 64 / 128 并发 | 185.9 / 223.4（push 单独 144.7） | push 和本卡拷贝也互相挤占 |
| push + pull 各 3×64 并发 | 376.9 | 两者基本相加 |
| 一次 post + join 的延迟（push 3×4 KiB） | 15.5 | RCCL AG 1 MiB/rank 33.5 |
| RCCL AG / A2A / RS（64 MiB/rank） | 209.7 / 199.8 / 202.0 | |

结论：

1. **SDMA 写本卡内存（本卡拷贝、pull）合计只有 ~1–1.2 TB/s**，peer 写进来（push）有 ~1.4 TB/s。
2. 所以 AG / A2A 的**两跳通用路径**有一个下界：接收端的引擎要往 `out` 里写 `R·M` 字节（`R−1` 份 bank→out 加本 rank 一份），64 MiB/rank 时约 `256 MiB / 1.1 TB/s ≈ 230–280 µs`，**大消息上比 RCCL（~200 µs）慢**。实测（§7）更准确的说法是：本卡引擎搬运的总字节数（本卡拷贝 + 往外 push）合计 ~1.1 TB/s，两跳 A2A 要搬 1.75·m、一跳只要 m。小消息上 SDMA 也不比 RCCL 快（§7：空 post + join ~10 µs，一次远端写 + FENCE ~18.5 µs，RCCL 1 MiB ~21 µs）。
3. **一跳**（peer 的引擎直接写进本 rank 的 `out`）只受 push 的 ~1.4 TB/s 限制，64 MiB/rank 约 145 µs（加本 rank 一份本卡拷贝约 186 µs），比 RCCL 快。这要求 `out` 在 peer 的地址空间里有映射，也就是零拷贝快速路径（`zero_symmetric_empty`）。
4. RS 天生是一跳：peer 把部分和 push 进本 rank 的 bank，CU 只读本卡内存做求和，不需要 SDMA 的本卡拷贝。

## 1. 接口（`primus_turbo/zero/collectives.py`，从 `primus_turbo.zero` 导出）

```python
zero_all_gather(x, group, *, out=None, chunks=None, num_queues=8, mode=None) -> Tensor      # [M, ...] -> [R*M, ...]
zero_reduce_scatter(x, group, *, out=None, chunks=None, num_queues=8, num_cus=None) -> Tensor  # [R*M, ...] -> [M, ...]
zero_all_to_all(x, group, *, out=None, chunks=None, num_queues=8, mode=None) -> Tensor      # [R*M, ...] -> [R*M, ...]
zero_all_reduce(x, group, *, out=None, chunks=None, num_queues=None, num_cus=None) -> Tensor  # 同形状，见 §9
zero_symmetric_empty(shape, dtype, group) -> Tensor
```

- 语义同 `all_gather_into_tensor` / `reduce_scatter_tensor` / `all_to_all_single`（等长），按第 0 维切分，contiguous。
- 所有工作排在当前 stream：post kernel →（RS：reduce kernel）→ join kernel。stream 越过 join 时 `out` 完整、`x` 可复用。所有 rank 在同一个 group 上按相同顺序调用；和融合算子共用 `ZeroPusher` 的 epoch。
- AG / A2A 按字节搬运，任意 dtype；RS 支持 bf16、fp32，fp32 累加，按 src rank `0..R−1` 的固定顺序相加，结果按位可复现。
- `mode`：通用路径用 `"push"` 还是 `"pull"`（None：push，见 §7）。`out` 位于 `zero_symmetric_empty` 分配的 buffer 里、且每 peer 块 > 2 MiB 时自动走一跳快速路径（所有 rank 的选择必须一致，见 §4；SPMD 下天然一致）。`num_queues` 对 AG / A2A 最多 8。
- 可以被 CUDA graph capture（gfx1250，2026-12-16 起）：每个形状先 eager 调用一次（第一次调用建 SDMA 队列、扩 workspace，capture 中会 `RuntimeError`）。从第一次被 capture 的调用起，epoch 和投递编号在设备上读和推进（以 host 的值为下限），replay 与 eager 调用可以在同一个 stream 上交替；此前 eager 调用照旧用 host 的值，不读写设备字。见 `docs/runtime/06` §6.4。

## 2. SDMA 原语：`Xfer` post（`zero_collective.h`）

融合算子用的 `Push` 每个 piece 是「一个 peer 的一片 + 一个 FENCE」，表达不了「一次拷贝后给多个 peer 发 FENCE」（pull 模式的发送端）、「只等 flag 不拷贝」（快速路径的接收端）、「没有 FENCE 的本卡拷贝和有 FENCE 的 peer 拷贝混在一次 post 里」。新增一个更一般的 post：

```cpp
struct Xfer {            // bytes from src to dst in the post's `chunks` pieces
    uint64_t src, dst, bytes;
    uint64_t poll;       // 0: none; else piece c first waits until the int64 at poll + c * poll_stride reaches poll_ref
    uint32_t poll_stride;
    bool     nocopy;     // pieces only poll / fence (sized from bytes)
    int      num_fences;
    uint64_t fence[kMaxPeers]; // after piece c: flag_value -> fence[k] + 8 c
};
struct XferPost { int num_xfers, chunks; uint32_t poll_ref; bool poll_ge; Xfer x[kMaxXfers]; };
void post_xfers(Poster *, const XferPost &, uint32_t flag_value, hipStream_t);
void post_xfers_pair(Poster *, const XferPost &, uint32_t, Poster *, const XferPost &, uint32_t, hipStream_t);
```

- piece `c` 是 `[c·P, min((c+1)·P, bytes))`，`P = roundup(ceil(bytes / chunks), 256)`；空 piece 什么都不发（发送端和接收端、reduce kernel 用同一个公式，所以空 piece 两边都跳过）。单片超过 64 MiB 拆成多个 COPY_LINEAR。
- item `it = c · num_xfers + x`（chunk 优先）放在队列 `it % Q`。每个队列一个 block：等本队列上一个 post 完成（和 `post` 共用 `done` / `seq`，所以和融合算子的 post 在同一个 poster 上自然串行），算出每个 item 的 dword 数并做前缀和，再并行写包，最后 done FENCE、wptr、doorbell。分到 0 个 dword 的队列不敲 doorbell：block 在等到 `done[i] >= seq−1` 之后直接用 CU 写 `done[i] = seq`（此时引擎在这个队列上没有未完成的包，done 仍然单调；融合算子等 `seq−1` 的条件不变）。小消息只用到部分引擎，join 不再等空闲引擎走一遍 doorbell → FENCE（第 7 轮，1–4 MiB +3–8%）。
- `post_xfers_pair` 把发送端（`ZeroPusher.poster`，引擎 `0..Q−1`）和接收端（`ZeroPusher._recv_poster`，引擎 `Q..2Q−1`）的 post 合进一次 launch。接收端的 POLL 会等 peer，必须在自己的引擎上，不能堵住发送端排在后面的包。

## 3. 每个 op 的包序列

记号：`e` 是本次 call 的 epoch，`bank(r)` 是 rank r 的 bank `e & 1`，`slot_r(src) = (src − r − 1) mod R`（`0..R−2`），槽位间距 `S = roundup(seg_bytes, 256)`。`F_op(src, c)` 是本 rank heap 里 op 的 flag `src·64 + c`（§5）。所有 POLL 都是 `>= e`。

### AllGather（`x` M 字节，`out` R·M）

| 路径 | 发送端（send poster） | 接收端（recv poster） |
|---|---|---|
| push（两跳） | 每个 peer p：`x → bank(p) + slot_p(rank)·S`，FENCE `F_AG(rank, c)@p`；本 rank：`x → out[rank]` | 每个 peer p：POLL `F_AG(p, c)`，`bank + slot(p)·S → out[p]` |
| pull（两跳） | `x → bank(rank)`，FENCE `F_AG(rank, c)@p` 给每个 peer；本 rank：`x → out[rank]` | 每个 peer p：POLL `F_AG(p, c)`，`bank(p) → out[p]` |
| 快速（一跳） | FENCE `READY(rank)@p` 给每个 peer；每个 peer p：POLL `READY(p)`，`x → out@p[rank]`，FENCE `F_AG(rank, c)@p`；本 rank：`x → out[rank]`（`x` 就是 `out[rank]` 时省掉） | 每个 peer p：POLL `F_AG(p, c)`（nocopy） |

### All2All（`x` R 块，每块 M 字节；`out` R 块）

| 路径 | 发送端 | 接收端 |
|---|---|---|
| push | 每个 peer p：`x[p] → bank(p) + slot_p(rank)·S`，FENCE `F_A2A(rank, c)@p`；本 rank：`x[rank] → out[rank]` | 每个 peer p：POLL `F_A2A(p, c)`，`bank + slot(p)·S → out[p]` |
| pull | 每个 peer p：`x[p] → bank(rank) + slot(p)·S`，FENCE `F_A2A(rank, c)@p`；本 rank 同上 | 每个 peer p：POLL `F_A2A(p, c)`，`bank(p) + slot_p(rank)·S → out[p]` |
| 快速 | FENCE `READY(rank)@p`；每个 peer p：POLL `READY(p)`，`x[p] → out@p[rank]`，FENCE `F_A2A(rank, c)@p`；本 rank 同上 | 每个 peer p：POLL `F_A2A(p, c)`（nocopy） |

### ReduceScatter（`x` R 块，每块 M 个元素；`out` M 个元素）

- 发送端：每个 peer p：`x[p] → bank(p) + slot_p(rank)·S`，FENCE `F_RS(rank, c)@p`。没有接收端的 SDMA。
- reduce kernel（CU，`zero_reduce_gfx1250.cu`）：G 个 workgroup 按地址顺序轮流取 16 KiB 的 tile（tile t 给 workgroup `t mod G`，所以先到的 chunk 先被处理，和到达流水）。tile 覆盖的每个 chunk c，线程 `src` 自旋等 `F_RS(src, c) >= e`，barrier 后每个线程读 R 份 16 B：本 rank 那份从 `x[rank]`，peer 那份从 bank 槽位，都是普通 load：flag 是在 system scope 下看到的，之后的 acquire fence 只让 L2 以下的 cache 失效，而引擎的写会到达 L2（bank 先填毒再跑的测试验证过），按 src `0..R−1` 用 fp32 依次相加，写 `out`。只读写本卡内存。
- 顺序：post → reduce → join。reduce 结束时所有 peer 的部分和已经到达并被读完；join 结束时本 rank 发出的拷贝完成，`x` 可复用。

## 4. 快速路径（零拷贝）

- `zero_symmetric_empty(shape, dtype, group)`：集合调用（所有 rank 同顺序），每次一块独立的 `SymmetricMemory`（IPC 映射到所有 peer），返回整块的 tensor。注册表按地址区间查找。
- `out`（AG / A2A）在这样的 buffer 里时走一跳：发送端直接写 peer 的 `out`。**要求所有 rank 传入的 `out` 在 buffer 里的偏移相同**（SPMD 下天然成立），这样 peer 的地址是 `heap_p + 偏移`。
- **READY 握手**：peer 直接写本 rank 的 `out`，而本 rank 的 stream 上可能还有更早的 kernel 在读这块 buffer（同一块 buffer 每层复用）。所以每个 rank 进入 call e 时先由自己的引擎给所有 peer 发 `READY(rank, c) = e`（每片一个），发送端对 p 的第 c 片先 POLL `READY(p, c) >= e`。READY 的 FENCE 是 send poster 队列 0 的第一个 item，不会被任何 POLL 堵住。
- 接收端的完成：每个 peer 的每片后面的 FENCE 升起 `F_op(p, c)`，接收端 recv poster 上的 nocopy item POLL 这些 flag，join 等它们，所以 stream 越过 join 时 peer 的数据已经落地。
- 所有 rank 必须做同样的选择（都在 symmetric buffer 里或都不在），否则会死锁。SPMD 下 buffer 来自同一次集合分配，天然一致。

## 5. Flag region

- 不改 heap 布局：`NUM_FLAG_REGIONS` 保持 6，FlyDSL backend 用它算 bank 偏移。用空闲的 region 5（`COLLECTIVES_FLAG_REGION`），里面按 1024 个 int64 一段分成子区：AG 0、RS 1024、A2A 2048、READY 3072，以及 all-reduce 的 reduce 完成 flag（RD 4096，本 rank 的 piece c 在 `rank · 64 + c`，只有本 rank 的 reduce kernel 写、本 rank 的引擎 POLL）。piece `(src, c)` 在子区内的下标是 `src · 64 + c`（< 512）；READY 也按 `(src, c)` 编号：READY 那个 xfer 每片 c 的 FENCE 写 `READY(rank, c)`，peer 发给 rank 的第 c 片 POLL `READY(rank, c)`（POLL 步长 8）。如果 READY 只有一个 slot 而 FENCE 带片偏移，第 c 片会写到 rank + c 的 READY，提前放行别的 rank 的 out。
- 为什么可以安全地复用（同一 slot 被不同 call 用作不同含义）：slot `(src, c)` 只有 src 写，值单调（epoch）。src 离开 call e 之前，它在 call e 发出的所有 FENCE 都已完成（join 等的 done FENCE 排在它们后面），所以本 rank 在 call e 里等 `>= e` 时，这个 slot 要么已经是 e，要么 src 还在 call e 里，不会被 src 更晚的 call 提前放行。分子区只是为了让诊断时各 op 的 flag 不混在一起。

## 6. bank 复用不变量与大消息

**不变量**：bank `e & 1` 在 call e+2 开始时空闲，即所有 peer 都已结束 call e。

证明（三个 op 一样）：rank r 在 call e 里会读写的 bank 内容有三种：peer 推进 r 的 bank（push 两跳、RS），r 的引擎从 r 的 bank 拷到 out（push 两跳的接收端）或 r 的 reduce kernel 读 bank（RS），peer 从 r 的 bank 拉（pull）。

1. r 结束 call e（stream 越过 join）时：r 的接收端拷贝（recv poster 被 join 等）和 reduce kernel（在 join 之前的 stream 上）都已完成；r 发出的推送 / 本卡拷贝都已完成。
2. peer p 要开始 call e+2，必须先结束 call e+1；而 p 结束 call e+1 需要 r 的 call e+1 数据（push：r 推给 p；pull：r 的 notify FENCE），这些包由 r 在 call e+1 里发出，排在 r 的 call e 的 join 之后。
3. 所以 p 在 call e+2 写 r 的 bank `e & 1`（push / RS）时，r 已经读完了 call e 的内容；r 在 call e+2 改写自己的 bank `e & 1`（pull 的本卡拷贝）时，p 在 call e+1 已经结束，而 p 对 call e 的拉取在 p 结束 call e 时就完成了。

快速路径不用 bank，它的 `out` 由 READY 握手保护（§4）。

**大消息**：

- 单片 > 64 MiB：post kernel 拆成多个 COPY_LINEAR。
- bank 上限 `DEFAULT_BANK_CAP`（默认 1 GiB，环境变量 `PRIMUS_TURBO_ZERO_BANK_MB` 可改；bank 按需增长，只有真的来了这么大的消息才会占这么多显存，最多 2 GiB / rank，MI455X 有 432 GiB）。一次 call 需要的 bank 超过上限时，按段循环：每段 `seg = floor(cap / ((R−1) · S_align))` 字节/peer（pull AG 是 `cap`），每段是一次完整的 call（自己的 epoch、bank、join），所以上面的不变量逐段成立。取舍：段边界会排空流水（下一段的 push 排在本段的 reduce / 拷贝之后），256 MiB 上限时 RS 1 GiB 要 4 段、比 1 GiB 上限慢 15–19%（第 5 轮）；1 GiB 上限让 R = 4 时每 rank 1 GiB 以内的 RS、FSDP 25–500 MiB 的梯度 bucket 都是一段。AG / A2A 的大消息建议走一跳路径（不用 bank，不分段）。
- `chunks`、`num_queues` 的默认值见 §7（数据）。

## 7. 默认值与数据

4 × MI455X，R = 4，bf16，`benchmark/ops/training/bench_zero_collectives_gfx1250.py`（µs：各迭代中位数、各 rank 最大值；尺寸是每 rank 的发送字节 m）。优化过程见 `agent/workspace/zero_collectives_gfx1250_20261212/`（每轮 summary、两进程取每行最小值）。

### 默认值（都由数据决定）

| 参数 | 默认 | 依据 |
|---|---|---|
| 一跳路径 chunks | 1（每 peer 一片，各占一个引擎） | 第 2 轮：AG sym 64 MiB ch 1/2/8 = 185/199/215 µs；一跳路径接收端不会提前消费分片，多片只增加串行的 drain |
| 一跳路径门槛 | 每 peer 块 > 2 MiB | 第 6 轮：更小的块 READY 往返比 bank→out 的本卡拷贝贵，走 push 两跳（A2A 1–4 MiB +21–35%） |
| 通用路径 mode | push | push 和 pull 在 AG 上互有胜负（≥ 64 MiB pull 好 1–4%，≤ 1 MiB push 好 ~13%），A2A 上 push 一直更好（64 MiB 107 vs 132 µs）；默认 push |
| 通用路径 / RS chunks | `clamp(per_peer // 8 MiB, 1, 8)` | RS 1/2/4/8/16 片扫描：默认值离最优 ≤ 3%；通用路径对 chunks 不敏感（受引擎总字节数限制） |
| num_queues | 8，lane 小于 16 时取 lane 的一半（AG / A2A 最多 lane 的一半） | 一次 launch 投递 send 和 receive 各 num_queues 个队列。> 8 时合计超过 16 个活跃队列，多出来的队列等 ~2.6 ms 轮转，每次 call 卡 ~2.8 ms（原来归因于收发共用引擎，docs/runtime/04 R1、R3 更正）；队列 registry 拒绝超过 lane 的 launch |
| RS reduce workgroup | 192 | 每个 workgroup ~66 GB/s 本卡流量。第 4 轮 32 → 128：跑在到达速度前面，并发 GEMM 的减速反而更小（13.7% vs 16.9%，RCCL ~20%）。第 8 轮 128 → 192：最后一批分片落地后的 reduce 尾巴缩短，RS ≥ 64 MiB +2–6%，并发总时间不变；256 再快 1–2% 但并发 GEMM 多慢 ~3% |
| bank 上限 | 1 GiB | 第 5 轮，见 §6 |

### 和 RCCL 对比（第 8 轮代码，RCCL µs / Zero µs，> 1 表示 Zero 快；两个进程逐行取最小）

| 类别 | 几何平均 | 范围 | 说明（sweep，每 rank 发送量） |
|---|---|---|---|
| AG 原地（x 是对称 out 的本 rank 块） | 1.088 | 0.75–1.32 | ≥ 16 MiB 全部 ≥ RCCL（64 MiB 1.30，1 GiB 1.11）；≤ 8 MiB 0.75–0.91 |
| AG 对称 out | 0.978 | 0.72–1.15 | 32–128 MiB 1.05–1.13，16 / 256 MiB 0.98，512 MiB–1 GiB 0.94–0.92（本卡那份拷贝和 push 合计已到引擎总吞吐，见下）；≤ 8 MiB 0.72–0.91 |
| A2A 对称 out | 0.998 | 0.71–1.20 | 32–128 MiB 1.07–1.20，256 MiB–1 GiB 0.99–1.03；≤ 16 MiB 0.71–0.81 |
| RS | 0.944 | 0.74–1.12 | ≥ 256 MiB 1.01–1.10（TP4-SP 形状 1.05–1.11），128 MiB 0.95，16–64 MiB 0.88–0.92，≤ 8 MiB 0.74–0.81 |
| AG 通用（任意 out） | 0.630 | 0.49–0.80 | 两跳，受引擎总字节数限制；push / pull 差 ≤ 4%（≥ 64 MiB pull 略好，≤ 1 MiB push 好） |
| A2A 通用 | 0.663 | 0.53–0.89 | 同上；push 一直比 pull 好 |
| 全部（主指标） | 0.860 | | 第 1 轮 0.784，第 6 轮 0.851 |

小消息（≤ 4 MiB）所有路径都在 RCCL 的 0.70–0.85：SDMA 的固定延迟（空 post + join ~10 µs，其中 post kernel ~4 µs、引擎从 doorbell 到写完 done ~2.6 µs；远端写 + FENCE ~18.5 µs；两跳或往返 ~25 µs）高于 RCCL 1 MiB 的 ~21 µs。第 7 轮让空队列不敲 doorbell，省掉了大部分「少用队列」能省的时间（~1–2 µs）。试过且无效：POLL interval（0x1 / 0x4 / 0x10）、post kernel 的 done 等待挪到写包之后、把 join 合进 post kernel（launch 间隙已被隐藏）、用 `hipStreamWaitValue32` 代替 join kernel（单次 3.25 µs，和一次最小 kernel 3.20 µs 一样，等 4 个值要 7.2 µs）。

一跳 AG / A2A 的大消息：把本卡那份拷贝拆到空闲队列上反而慢 7–8%（AG 1 GiB 2484 → 2684 µs）。本卡拷贝并不受单引擎限制，并发的本卡流越多越抢 push 的吞吐；3 份 push 加 1 份本卡拷贝合计 ~1.7 TB/s，已是引擎总吞吐。RCCL 用 CU 做本卡那份拷贝，不占这部分。

RS 中等消息（16–128 MiB）：分片按链路串行（`num_queues` = peer 数）每多一片 +~7 µs；每条链路两个队列交错（`num_queues` 6，chunks 4）也不比默认好。剩下的差距是最后一批分片落地后的 reduce 尾巴，只能靠更多 workgroup 缩短（第 8 轮）。

### 和计算并发（另一条 stream 上的 hipBLASLt 16384×7168×8192，llama3.1-70b TP4 MLP）

| op | RCCL：GEMM 减速 / 总时间 | Zero：GEMM 减速 / 总时间 |
|---|---|---|
| AG 64 MiB（push 通用路径） | +20.8% / 1097 µs | +1.1% / 920 µs（不同进程间有 +2% 和 +16% 两种情况） |
| AG 64 MiB（对称 out） | +20.3% / 1096 µs | +10.2% / 1003 µs |
| RS 256 MiB | +20.4% / 1086 µs | +15.5% / 1040 µs（第 8 轮，192 个 workgroup；128 个时 +15.2% / 1040 µs） |
| A2A 64 MiB（push） | +5.2% / 959 µs | +1.8% / 929 µs |
| A2A 64 MiB（对称 out） | +5.4% / 959 µs | +2.7% / 933 µs |

RCCL 的 AG / RS 是 256 个 workgroup × 256 线程、A2A 是 224 × 512，几乎占满所有 CU；Zero 的 AG / A2A 只有 post kernel（8–16 个 64 线程的 block，几 µs）和 1 个 join block，RS 的 reduce 192 个 workgroup。

### RS 的 reduce kernel

单独跑（256 MiB 输入、无等待）：16 / 32 / 64 / 128 个 workgroup = 311 / 167 / 95 / 57 µs，即每个 workgroup ~66 GB/s 本卡流量（R + 1 个流），线性扩展。每 lane 在飞的访存加倍反而慢 25–30%（256 VGPR + spill，第 3 轮）。ISA：主循环先连续发 16 条 `global_load_b128`（4 个源 × 4 组）再等，没有 spill（bf16 R=4 144 VGPR）；每个 CU 的上限不是在飞的访存数。

## 8. 改过的共享文件与回归

共享文件（都是新增，不改已有的协议、flag 下标、heap 布局；没有动 `sys_sync.cuh` 和 `zero/csrc/hipkittens/`）：

| 文件 | 改动 |
|---|---|
| `zero/csrc/collective/zero_collective.h` | `Xfer` / `XferPost` / `xfer_piece`、`post_xfers`、`post_xfers_pair`、`ReduceArgs` / `reduce` 的声明 |
| `zero/csrc/collective/zero_collective_gfx1250.cu` | Xfer post kernel（`xfer_block` / `xfer_kernel`）和两个 host 入口；融合算子用的 `post_block` 不变。第 7 轮：空队列由 post kernel 写 done |
| `zero/csrc/pytorch/zero_collective.{hpp,cpp}`、`bindings.cpp` | `Poster.post_xfers`（单个或成对）、`reduce` 绑定（all-reduce 加了 `done`、`tiles`，默认 0） |
| `zero/csrc/collective/gfx1250/zero_reduce.cu`、`ReduceArgs` | all-reduce：`done` / `tiles` 非空时每个 tile 写完后计数，piece 的最后一个 tile 升起完成 flag（§9）；为空时和原来一样 |
| `primus_turbo/zero/collective_gemm.py` | `ZeroPusher.xfers`、接收端 poster（`_recv_poster_get`）、`COLLECTIVES_FLAG_REGION = 5` |
| `primus_turbo/zero/__init__.py` | 导出 `zero_all_gather`、`zero_reduce_scatter`、`zero_all_to_all`、`zero_symmetric_empty` |

回归（`agent/workspace/zero_collectives_gfx1250_20261212/regress.sh`，容器 `rccl-test`，`HSA_ENABLE_SDMA=0`）：改共享文件的轮次（第 7 轮）跑完整回归，只改新文件的轮次跑 quick。

| 回归 | 结果（第 7 轮代码） |
|---|---|
| `test_zero_collectives_gfx1250.py` n = 4 / 3 / 2，`--share-gpu` | 136 / 136 / 136 / 89 例全过（含与 `zero_ag_gemm` / `zero_gemm_rs` 背靠背混合、毒化 bank、RS 逐位确定、graph capture 报错） |
| `test_zero_a2a_gemm_gfx1250.py` n = 4 / 3 / 2 | 通过 |
| `zero/tests/` 单卡 pytest | 61 passed，2 skipped |
| `test_zero_collective_gemm_gfx1250.py` share / quick / full × hip / flydsl / mixed | 全过 |

第 8 轮只改 `zero_reduce_gfx1250.cu` 的默认 workgroup 数：collectives n = 4 quick（89 例）通过。

## 9. AllReduce（`zero_all_reduce`）

语义同 `dist.all_reduce`（SUM），任意形状，contiguous，bf16 / fp32。`out` 可以是新分配的、给定的、`x` 本身（原地），也可以在 `zero_symmetric_empty` 的 buffer 里。fp32 累加，按 src `0..R−1` 的固定顺序相加，所以各 rank 结果逐位相同，重复调用逐位可复现。

### 一次调用（AR-1）

把 `x` 拉平分成 R 块，每块 `B = floor(n / R)` 个元素向下对齐到 256 B；块 r 归 rank r 归约。每段（§6，bank 上限）是一次 call：

| 步骤 | 内容 |
|---|---|
| post 1（send + recv 一次 launch） | send：每个 peer p：`x[p] → bank(p) + slot_p(rank)·S`，FENCE `F_RS(rank, c)@p`（和 RS 一样）。recv：对称 out：每个 peer p 的 nocopy POLL `F_AG(p, c)`；否则 POLL `F_AG(p, c)` 后 `bank + (R−1)·S + slot(p)·S → out[p]` |
| post 2（send poster） | 每个 peer p：POLL `RD(rank, c) >= e`，`out[rank] → out@p[rank]`（对称 out，一跳）或 `→ bank(p) + (R−1)·S + slot_p(rank)·S`（两跳），FENCE `F_AG(rank, c)@p` |
| reduce kernel | 同 RS（§3）：等 `F_RS(src, c)`，求和写 `out[rank]`。每个 tile 写完后 release（system scope）+ `wait_mem_all` + barrier，再给它覆盖的每个 piece 的计数器加 1；piece 的最后一个 tile 把 `RD(rank, c)` 写成 epoch |
| join | 等 send / recv 两个 poster；`join_call` 顺带把 tile 计数器清零（`ZeroPusher.counters` 的一组，下次 call 从 0 开始） |

- **不会死锁**：post 2 的项在每个 send 队列上都排在 post 1 的全部 RS 推送之后，RS 推送没有 POLL，总能完成；`RD(rank, c)` 只依赖各 peer 的 RS 推送；recv 的 POLL 在另一组引擎上。gfx1250 的 post 只等 ring 空间、不等上一个 post 完成，所以一次 call 里同一个 poster 可以 post 两次。静态计划（`_ar_plan`）把 reduce 写成 step（等 `F_RS`、写 `out[rank]` 的 piece、产生 `RD`），由 `plan.check` 检查（R = 2..8，一跳 / 两跳）。
- **对称 out 不需要 READY**：rank r 发给 p 的 piece c 要等 r 的 reduce 做完 piece c，而这需要 p 在本次 call 的 RS 推送已经到达，也就是 p 已经进入本次 call（p 的 stream 上更早的 kernel 都结束了）。
- **原地（`x` 就是 `out`）**：rank r 写进 p 的 `out[r]`（= p 的 `x[r]`）的 piece c，是在 p 把自己 `x[r]` 的 piece c 推给 r 之后（r 的 reduce 等过 p 的 FENCE）；两跳时 p 的接收端拷贝也排在这之后。本 rank 的块由 reduce 在同一个 tile 里先读后写。
- 尾部（不足 R 个 256 B 块的元素）补零后在临时 buffer 上同样做一次（两跳），再拷回。
- 单片 > 64 MiB 照常拆 COPY_LINEAR；bank 上限按 `(R−1)·S`（对称）或 `2(R−1)·S`（两跳）分段。

### 默认 chunks（`default_ar_chunks`）

每块 ≥ 32 MiB 时 `round(8 / (R−1))`，更小时最多 2。依据（对称 out，µs，每 rank 的 m）：

| R | m | 1 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|
| 4 | 1 MiB | 38.9 | 38.6 | 47.5 | 51.9 | 66.4 |
| 4 | 64 MiB | 110.2 | 108.8 | 110.4 | 110.7 | 124.6 |
| 4 | 256 MiB | 336.9 | 315.3 | **297.1** | 305.9 | 324.5 |
| 4 | 1 GiB | 1215.5 | 1136.3 | **1062.2** | 1064.0 | 1123.7 |
| 3 | 1 GiB | 1136.4 | 1048.2 | 1018.6 | 1006.7 | **972.9** |
| 2 | 1 GiB | 903.2 | 807.0 | 770.6 | 755.3 | **737.3** |

每个 piece 每个 peer 是 send 队列上一个带 POLL 的项，(R−1)·chunks 超过 8 个队列后同一队列上的项串行排空；小消息上每多一个 piece 多一条「推送 → reduce → 发送」链的延迟（R = 4、1 MiB 每片 +~5 µs）。16、32 片在所有尺寸上都差很多（R = 4、1 GiB 1384 / 1421 µs）。R = 8 没有测过（公式给 1）。

### 数据（4 × MI455X，R = 4，bf16，`benchmark/collective/bench_zero_collectives_gfx1250.py --ops ar`，2026-12-17）

busbw `2 (R−1)/R · m / t`。µs：各迭代中位数、各 rank 最大值；AR-0（RS + 原地 AG 两次调用，提交 2962f853）和 AR-1 同一会话交替各跑两次，取每行最小值。

| m | RCCL | AR-0 对称 | AR-1 通用 | AR-1 对称 | AR-1 原地 | RCCL / AR-1 最好 |
|---|---|---|---|---|---|---|
| 1 MiB | 24.3 | 45.2 | 38.1 | 37.1 | 38.1 | 0.66 |
| 4 MiB | 28.8 | 51.6 | 41.9 | 38.8 | 40.5 | 0.74 |
| 16 MiB | 44.7 | 65.5 | 63.6 | 54.9 | 55.8 | 0.81 |
| 32 MiB | 66.5 | 84.9 | 89.7 | 71.1 | 71.1 | 0.94 |
| 64 MiB | 106.9 | 123.8 | 147.8 | 107.9 | 107.7 | 0.99 |
| 128 MiB | 192.4 | 194.3 | 232.7 | 172.4 | 170.2 | 1.13 |
| 256 MiB | 356.1 | 339.0 | 443.7 | 298.0 | 301.3 | 1.20 |
| 512 MiB | 618.8 | 609.7 | 857.8 | 551.6 | 552.9 | 1.12 |
| 1 GiB | 1142.9 | 1145.3 | 1687.6 | 1062.1 | 1079.0 | 1.08 |
| DDP bucket 25 MiB | 56.7 | 75.7 | 78.8 | 65.4 | 65.1 | 0.87 |
| DDP bucket 160 MiB | 249.1 | 228.2 | 286.3 | 203.4 | 204.6 | 1.22 |
| DDP bucket 500 MiB | 599.1 | 599.7 | 834.7 | 540.7 | 540.3 | 1.11 |

- 几何平均 RCCL / 最好（对称、原地，表中 15 行）：AR-0 0.804，AR-1 0.934。≥ 64 MiB AR-1 都不慢于 RCCL（0.99–1.22）；1 GiB 的 1062 µs 对应 busbw ~1.5 TB/s。
- ≤ 16 MiB 是 RCCL 的 0.65–0.81：一次 post + join 加一条「推送 → reduce → 发送」链，仍高于 RCCL 的 ~25 µs（AR-2 的对象）。
- 通用路径（任意 out）比对称慢 1.2–1.6×：接收端要把 `(R−1)·B` 从 bank 拷进 `out`，和推送共用引擎总吞吐（§0）。
- 和计算并发（另一条 stream 上的 hipBLASLt 16384×7168×8192，AR 256 MiB 对称 out）：

| | AR 单独 | GEMM 减速 | 总时间 |
|---|---|---|---|
| RCCL | 356 | +38% | 1245 |
| AR-0 | 339 | +25% | 1127 |
| AR-1 | 296–300 | +7.3% | 969–983 |

  CU 侧两者一样（192 个 reduce workgroup），GEMM 减速差别的原因没有定位。

验证：`tests/collective/test_zero_collectives_gfx1250.py`（`Suite.ar`：fp64 参考、各 rank 结果 sha256 相同、第二次调用逐位相同；5 种 `out` × bf16 / fp32 × 1 个元素到 1 GiB，非对齐尾部，chunks 1–64（64 片时 piece 小于 tile，一个 tile 跨多个 piece），num_queues / num_cus 变化，out 毒化，超过 8 MiB bank 上限的分段）；`test_zero_plan.py::test_all_reduce_pass`。n = 4 完整 262 例、n = 4 / 3 / 2 quick 210 例、`--share-gpu` 210 例、collective GEMM n = 4 quick 全过。

训练步：本仓库的训练步基线（`bench_moe_ep.py`，EP4）不用 all-reduce，收益只在算子级；DDP / 数据并行的梯度 all-reduce 没有端到端脚本。

### 下一步

- **AR-2 小消息 one-shot**：每个 rank 把整个 `x` 推进所有 peer 的 bank，各自 reduce 全部 `n` 个元素（每 rank 读 `R·n`，只有一次远端写 + FENCE 的延迟），用于 ≤ 8–16 MiB。
