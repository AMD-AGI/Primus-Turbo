# 06 · 推荐的 Runtime 设计（方案 B：lease/context + 静态计划）

本文是设计草案，不是实现。每条规则注明依据。依据来自实验的，标出实验编号；依据还不够的，写明待定的实验（编号见 [03](03-experiment-plan.md)）。

## 1. 范围与非目标

**Runtime 负责：**

- gfx1250 SDMA 的硬件抽象：包编码、ring、doorbell、内存序；
- 队列的创建与独占借用（lease）；
- 统一的 signal 语义；
- 设备侧和主机侧的投递接口；
- 静态传输计划的构建与校验；
- 对称内存的注册与生命周期；
- 调试用的 watchdog。

**Runtime 不负责：**

- 运行时调度，也不选择"何时传什么"（这些由算子决定）；
- 数据缓冲的分配和布局（bank、staging、routing 归算子）；
- reduce 和任何算术；
- 跨引擎的带宽分配（硬件上不存在，见 05 §1）；
- gfx950 兼容（本阶段不考虑）。

## 2. 分层

```mermaid
flowchart TB
  subgraph OPS["算子层（保留各自的协议）"]
    EP["ZeroEP：路由、slot/generation、到达计数"]
    CG["Collective GEMM：tile 顺序、chunk 几何、epilogue"]
    CO["AG / RS / A2A"]
    MOE["ZeroMoE（规划中）"]
  end
  subgraph RT["Runtime"]
    L3["L3 计划：Plan 构建 / 校验 / 启动；Signal 池；watchdog"]
    L2["L2 资源：QueueRegistry、Lease、Context、预算；对称注册"]
    L1["L1 队列：Queue（ring、游标、空间检查）；reserve / emit / commit"]
    L0["L0 硬件抽象：gfx1250 包编码、doorbell 序、scope、能力表"]
  end
  KFD[("libhsakmt / KFD")]
  OPS --> L3 & L1
  L3 --> L2 --> L1 --> L0 --> KFD
```

- L0、L1 是 **header-only 的内联代码**，算子 kernel 直接调用。设备侧投递不引入额外的 kernel launch。
- L2、L3 是主机侧代码（C++，Python 只是薄封装）。它们只在 setup 时或每次启动时运行一次，不在包级热路径上。
- 算子可以直接用 L1（动态投递，例如 EP），也可以用 L3（静态计划，例如 collective GEMM）。

## 3. 队列与引擎归属模型

### 3.1 QueueRegistry

- 每个进程、每张卡一个。第一次使用时一次性创建预算内的全部队列（创建 ~7 ms/个，只能放在初始化阶段【实验 E01 qcost】）。
- 预算默认为 **每引擎 1 个，共 16 个**，可配置，上限为每引擎 6 个、每卡 96 个【源码/实验 E06】。（P2 实现时，EP、collective 的 send / receive / gated poster 同时存在需要每引擎 2–3 个，默认上限取 4。）位图在所有进程之间共享，多进程（例如每卡多个 rank）时要按进程分摊。
- 创建按 `SDMA_BY_ENG_ID` 指定引擎。某引擎满了（ENOMEM）就记录下来，并换到别的引擎，不静默失败。
- **ROCr 共存**：Registry 必须在任何 ROCr SDMA 拷贝之前创建，否则一个队列都建不出来【实验 E06】。先创建时 ROCr 会退回 blit kernel，也就是说 `hipMemcpy` 的 D2D/P2P 改用 CU 执行，需要在文档中说明。长期方案见 [08](08-research-opportunities.md)（共用 thunk）。
- 每个队列：4 MiB ring（uncached 显存，或者主机投递用的主存 ring），rptr/wptr 页，doorbell，以及显存里的写游标。

### 3.2 Lease 与 Context

```text
Context = { device, process group, stream, Lease, signal 区间, epoch 字, 名字 }
Lease   = 一组独占的 Queue，带属性 { engines: spread | 指定, may_block: k }
```

规则：

1. **独占。** 一个队列同一时间只属于一个 lease，所以每个队列只有一个写者，不需要设备侧原子预留。它替代现在"所有使用者必须在同一 stream 投递"的未强制约定（02 §8 第 4 条）。
2. **lease 绑定 stream。** 同一 context 的投递按 stream 序发生。需要并发的两个算子使用两个 context。
3. **分散到不同引擎。** 包速率按引擎线性增长【实验 E02 rate】，并且不同引擎的队列有互不影响的 FIFO 序。带宽不需要分散：单引擎即满【实验 E01】。
4. **阻塞预算。** `may_block` 声明这个 lease 中最多有几个队列会预投递等待。Registry 统计全卡的总数。初步数据显示 1–2 个阻塞队列与基线接近，4–6 个使其他引擎慢 ~1.5×【实验 E04 hol_pollcost，初步】。默认预算暂定为保守的每卡 2，由 E09 最终确定。
   - 这与 §8 的"用 ≥ 8 个队列掩盖每块的远端信号"冲突：GEMM-RS 这类每个队列都先等待再拷贝的计划需要 8 个阻塞队列。
   - E09 要回答的正是两者的取舍：阻塞队列的代价是否大于信号掩盖的收益。因此它被排在第二批实验的第一优先级。
5. **lease 的生命周期 ≥ 使用它的所有在途投递。** 释放 lease 前要等待它的完成信号，或者做一次 stream 同步。
6. **等待队列与发送队列不得共用引擎（硬规则）。** 每个引擎只承载一类队列：
   - **W（等待）**：队列里预投递了等待跨 rank 或 CU 信号的 POLL / WS，例如 AG/A2A 的 recv、GEMM-RS 这类"先等 tile 计数再拷"的队列、GEMM-A2A 的 notify / pull；
   - **S（发送）**：投递时数据已就绪，队列里没有等待，例如 EP dispatch/combine、AG-GEMM、A2A-GEMM、AG/A2A 的 send。

   依据：E12 在真实 AG/A2A 上复现了 ~2.7 ms 的卡顿，收发共用引擎就会出现，`num_queues = 16` 时几乎每次都出现，9 / 12 时在大消息上出现【实验 E12】。E04 的隔离结论（同引擎 POLL 不阻塞另一个队列）仍然成立，但它只覆盖"等待开始之后才敲 doorbell"的时序，不能据此放开收发混跑。机制查清之前，每类最多 8 个引擎（等价于现在的 `num_queues ≤ 8` 加收发分组）。收发不相交时（4 / 8 队列）也有偶发 2–13 ms 的长尾，来源未查清。

建议的默认划分（16 引擎，按类划分；同一类的不同使用者可以在同一引擎上各有队列，每引擎最多 6 个）：

| 类 | 引擎 | 使用者 | 理由 |
| --- | --- | --- | --- |
| S | 0..7 | EP dispatch/combine；AG-GEMM、A2A-GEMM；AG/A2A 的 send | EP 是 14 KiB 级的行拷贝：8 引擎 ×12.3 M/s × 14 KiB ≈ 1.4 TB/s，连续行合并成段后包数更少；块级拷贝单引擎即满带宽 |
| W | 8..15 | AG/A2A 的 recv；GEMM-RS；GEMM-A2A 的 notify / pull | 多队列是为了掩盖每块的远端信号（§8）；阻塞数受 `may_block` 预算约束 |

现有代码不满足这个划分：GEMM-RS 的先等后拷队列在 send poster（引擎 0..7）上，EP 用 0..15。P2 的 Registry 按类强制。

**P2 的实现**（`csrc/runtime/sdma/registry.cuh`，gfx1250）：

- Registry 按引擎区间强制分类（S 0..7，W 8..15）。EP 用 S 引擎，默认 8 个队列；GEMM-RS 的 gated push 用自己的 W poster；AG/A2A 和 GEMM-A2A 的 receive 用 W。
- 与上表的差别：GEMM-A2A 的 notify 和单跳 AG/A2A 的 send（等 READY）也会等待，但它们与 receive 在同一次 launch 中投递，放到 W 引擎会让同一次 launch 的两个等待队列共用引擎（E12 的时序），所以暂留 S 引擎。这条规则比"W/S 不共用"更细：**同一次 launch 中会等待的队列不共用引擎**。E12 后续实验确认机制后再定最终划分。
- 队列按需创建、归还后复用，而不是初始化时一次建好；EP 的 context 按 `(device, group)`，stream 切换由 lease 用 event 串行（见 09 P2 进度）。

## 4. 传输执行接口

### 4.1 包级（L0，内联）

```cpp
namespace zero_rt::gfx1250 {
// Each returns the number of dwords it wrote at ring[(at + k) & mask].
DEV int copy(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t src, uint64_t dst, uint32_t bytes);
DEV int copy_ws(uint32_t *ring, uint64_t at, uint32_t mask, const CopyWs &);   // wait → copy → signal
DEV int copy_mcast(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t src, const uint64_t *dst, int n, uint32_t bytes);
DEV int poll(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t addr, uint32_t ref, Cmp, uint16_t interval);
DEV int fence(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t addr, uint32_t value);   // CPV, SYS
DEV int fence64(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t addr, uint64_t value);
DEV int atomic_add64(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t addr, uint64_t v); // CPV set
DEV int cond_exe(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t addr, uint32_t ref, uint32_t skip_dw);
DEV int indirect(uint32_t *ring, uint64_t at, uint32_t mask, uint64_t ib, uint32_t dwords);
constexpr int kCopyDw = 7, kPollDw = 6, kFenceDw = 4;
constexpr int ws_dwords(bool wait, bool signal) { return 7 + (wait ? 7 : 0) + (signal ? 5 : 0); }
}
```

- 编码集中在一处，并带有从 ROCr `sdma_registers.h` 移植的字段说明。所有新包都已经在固件 36150 上通过功能测试【实验 E04 newpkt】。
- ~~`atomic_add64` 统一设置 CPV~~：待 E18。ROCr 在 gfx12.5 上的 ATOMIC 头没有 CPV（scope [21:20]、temporal_hint [24:22]），Zero 现在的编码就是 scope = SYS，和 ROCr 一致；FENCE、POLL 的字段和 ROCr 不一致（02 §7 第 2 条）。E18 之前编码保持不变。
- 默认 scope 为 SYS：实测 DEV scope 的 signal 并不更快【实验 E02 rate s_dev】。

### 4.2 设备侧（L1，内联）

```cpp
namespace zero_rt {
struct Queue {               // one per leased queue, in device memory
    uint32_t *ring;  uint32_t mask_dw;
    uint64_t *wptr;  uint64_t *doorbell;  const uint64_t *rptr;
    uint64_t  cursor;        // bytes, monotonic; single writer (the lease owner)
    uint64_t  free_upto;     // cached rptr + ring_bytes
};

struct Span { uint32_t *ring; uint64_t at; uint32_t mask; };

// One thread: wait for ring space (re-reads rptr only when the cached bound is passed), return the span.
DEV Span reserve(Queue &q, uint32_t dwords);
// Any threads: write packets into the span with the L0 encoders.
// One thread, after the writers' stores are ordered (block barrier): release to engines, wptr,
// release, doorbell, advance the cursor.
DEV void commit(Queue &q, const Span &s, uint32_t dwords);

// CU side of signals.
DEV void signal_release(const Signal &s, uint64_t add);          // sys-scope release + atomic add
DEV void wait_acquire(const Signal &s, uint64_t target);         // spin (>=), then acquire
}
```

**ring 空间只保留一种约定：读 rptr。**

- rptr 由固件维护，不需要额外的包。done FENCE 约定则在每次投递末尾加一个 FENCE，跟在远端写后面就是 ~4.5 µs 的队列占用【实验 E02】。
- 用缓存的 `free_upto` 避免每次都读主存。
- 完成检测与 ring 空间分开：需要完成信号的地方显式发 signal。
- 依据：EP 长期用 rptr 约定、没有问题【源码】；E07 的 ring 回绕测试（4 圈、包跨 ring 末尾）数据正确【实验】。
- 【假设】rptr 在包被取走后就推进（而不是执行完成后），对 ring 复用来说这已经足够。

**统一 9 个 doorbell 位点**：都改为 `reserve → emit → commit`。commit 是唯一写 wptr 和 doorbell 的地方，arch 层的 release 只放在这里（`Xfer` 现在的裸 fence 也一并消除）。

**开销约束**：

- writer 状态是 wave 内一致的几个标量（ring 指针、mask、起点），编译器可以放进 SGPR。
- 只用 8 B LDS 广播起点；单 wave 写者用 `readfirstlane`，连 LDS 也不用。
- 不新增 kernel：EP 的 dispatch/combine kernel、collective 的 post kernel 继续自己写包，只是改用这套接口。

**P1 的实现**（`csrc/runtime/sdma/ring.cuh`，行为不变；与上面接口的差别在 P3 收敛）：

- `reserve(const DeviceQueue &q, uint64_t bytes)`：thread 0 等 `q.w + bytes - rptr ≤ ring_bytes`，返回起点 dword。沿用现有 `DeviceQueue`，没有新 `Queue` 结构，也还没有 `free_upto` 缓存（它会改变读 rptr 的频率，属于性能改动）。
- `commit<Release R>(DeviceQueue &q, uint64_t end, bool doorbell = true, bool last = false)`：全 block 调用，各线程 release、`__syncthreads`，然后 thread 0 写 wptr、release、写 doorbell，`last` 时推进 `q.w`。7 个位点原来都是这个序列，所以 barrier 放在 commit 里。只读 thread 0 的 `end`。
- `Release::Engines` 为 `zero_arch::release_to_engines()`；`Release::System` 为裸的 system-scope release，只给 `Xfer`（`xfer_block`）用。gfx1250 上两者是同一条指令，gfx950 上后者是 L2 回写：为保持 gfx950 行为不变，`Xfer` 的裸 fence 没有消除，只是挪进了 commit。
- 新包编码（WS、FENCE_64B、MULTICAST、COND_EXE、INDIRECT）在 `gfx1250/packets.cuh`，和 `sdma_probe.cu` 在 MI455X 上跑通的编码逐字一致；INDIRECT 前的 8 dword 对齐和 IB 尾部补齐照 amdgpu 做，是否必需未测。
- collective 的 done FENCE 约定保留（去掉它属于 P3）。

### 4.3 统一 Push、Xfer 和 EP 投递

三者的共同核心是"条目 → 包"：

```cpp
struct Item {                // one transfer piece
    uint64_t src, dst; uint32_t bytes;
    Wait     wait;           // none | {signal, target, cmp}
    Notify   notify;         // none | {signal, add} | {addr, value}
};
// Policy decides which queue gets item k and in what order (per_link, round-robin, uneven
// blocks, order_rot, EP's per-destination segments). It is a template parameter, inlined.
template <class Policy> DEV void post_items(Lease &, const Policy &, int n_items);
```

| 现有 | 对应 |
| --- | --- |
| `Xfer` 条目 `[POLL] → COPY → FENCE` | `Item{wait, copy, notify}`，Policy = 轮转 |
| `Push`：`blocks` / `per_link` / `order_rot` / chain | 同一个 Item，Policy 不同；chain 变成计划里的 signal 依赖 |
| EP dispatch：每行或每段 COPY + 元数据 COPY + ATOMIC 到达字 | 由 dispatch kernel 从路由结果生成 Item（动态），Policy = 按目的 rank 分段；到达字用统一 Signal |
| GEMM-A2A 的 notify/pull | 两个 Item 序列分属两个 lease |

`Item` 可以按配置编码为 `POLL + COPY + FENCE`，或编码为一个 `COPY_WS` 包（wait 和 signal 合在一起，少两个包头）。远端 signal 的代价与单独的 FENCE 相同（~4.5 µs）【实验 E02】，所以合并只节省包数，不节省信号时间。

### 4.4 主机侧（L2/L3）

```python
rt  = primus_zero.runtime.sdma(device)                       # QueueRegistry, created on first use
ctx = rt.context("collective_gemm", group, stream,
                 queues=8, engines="spread", may_block=8)    # Lease + signal range + epoch word; 8 waiting queues exceed the default budget (§3.2)
sig = ctx.signals(64)                                        # 64-bit counters, one per cache line (E14)
win = rt.register(heap)                                      # symmetric registration: per-rank bases

plan = ctx.plan()                                            # static plan builder
for c in range(chunks):
    for d in peers:
        plan.item(queue=q_of(c, d),
                  wait=(tile_counter[c], tiles_per_chunk),   # relative target, >=
                  copy=(stage(c, d), win.at(d, bank(c)), nbytes),
                  notify=(win.signal(d, flag(c)), 1))
plan = plan.build()            # encodes; checks ring fit, wait budget, deadlock freedom (§6.5)
plan.launch(stream)            # device-side: one small kernel patches targets / posts, or IB replay
ctx.wait(stream, plan.done)    # stream-ordered completion (CU wait on the plan's done signal)
ctx.retain(tensor, until=plan.done)  # keep op-owned buffers alive until the engines are done
```

- `launch` 的默认实现等同于现在的 post kernel：写完整的包序列。E11 证实 IB 重放更便宜后，改为"补丁 + INDIRECT"。
- 不支持主机投递的 graph capture；设备侧 launch 可以被 capture（epoch 在设备上，见 §6.4）。
- **主机投递**（主存 ring，主机写 wptr 和 doorbell）延迟最低（往返 ~1.5 µs，CU 路径 ~4.5 µs）【实验 E03】，但需要主机知道 GPU 侧的就绪时刻。只用于两种情况：启动时就已就绪的传输（例如 AG 的本地输入），以及 eager 模式下的小消息。

### 4.5 哪些内联，哪些由 Runtime 管理

| 内联（设备侧，零额外 launch） | Runtime 管理（主机侧，setup 时或每次启动一次） |
| --- | --- |
| 包编码；reserve / emit / commit；CU 侧 signal_release / wait_acquire；Item 编码与 Policy | 队列创建；lease 与预算；signal 池；对称注册与生命周期；计划构建、校验与 IB 缓冲；watchdog；retain |

## 5. 内存序模型

每条边的规则（"必须"是 Runtime 的 API 保证或算子必须遵守的契约）：

| 边 | 规则 | 依据 |
| --- | --- | --- |
| CU 写数据 → SDMA 读（启动时就绪） | 投递前 system-scope release，然后写 wptr、release、写 doorbell；全部在 `commit` 里完成 | 【源码】`release_to_engines`；【实验】所有测试数据正确 |
| CU tile 写数据 → 预投递的 SDMA 读 | 每个产生数据的 wave：存储 → 等存储完成 → system-scope release → 原子加 tile 计数（`signal_release`）；SDMA 用 `≥` 比较等待 | 【源码】collective GEMM epilogue；【实验】E04 ws、newpkt 数据正确 |
| SDMA 写 → 本卡或远端 CU 读 | SDMA 拷贝（dst SYS scope）→ FENCE / signal（SYS、CPV）；CU 用 system-scope load 看到信号后 **必须 acquire** 再读数据，包括 TDM load | 【实验】bwcheck；现有 AG-GEMM / A2A-GEMM 消费侧缺 acquire（02 §7 第 3 条），按此规则需要补上；E15 验证 |
| 同队列 SDMA → SDMA | 同一队列内的包按 FIFO 开始执行；sync 包（FENCE、signal、POLL）等前面的写完成后才执行。两个 COPY 之间是否会重叠执行【未知】：需要顺序时插 sync 包 | 【实验】E02（远端写后的 sync 包要 ~4.5 µs，说明在等写完成）、bwcheck |
| SDMA（rank A）→ SDMA（rank B） | A：COPY 到 B → signal 到 B 本地的字；B：预投递的 POLL / WS 等待该字 → 读数据。信号放在读端（B 本地）：比放在写端快 ~2 µs | 【实验】pingpong（功能和延迟）；数据校验待 E15 |
| 主机 → SDMA | 主存 ring：写包 → `sfence` → wptr → doorbell | 【实验】E03 host_post、E07 |
| 不同队列之间 | **没有任何顺序保证**，只能通过 signal 建立 | 【源码】独立 HQD |

scope 与位宽：

- 默认一律 SYS scope。
- POLL_REGMEM 只比较 32 位（带 mask）。64 位计数用 FENCE_64B 写、用 WS（64 位 wait）或 POLL_MEM_64B（未测）等。用 32 位比较时，target 必须在 2^31 范围内单调（epoch 设计见 §6.4）。

## 6. 依赖与推进模型

### 6.1 Signal

```text
Signal = { addr (64-bit word, own cache line), owner GPU, producers: CU | SDMA, consumers: CU | SDMA }
语义：单调递增计数；等待条件 value >= target；target = epoch_base + k，在设备上计算
```

- **用 `≥`，不用 `==`。** 相等比较一旦错过目标值就会永久挂起（POLL 没有可用的超时【实验 E04】），现在 GEMM-RS 就存在这个风险（02 §3(f)）。
  - POLL_REGMEM 的 `≥` 比较已在生产代码中使用【源码】。
  - WS 包的 wait 段在本研究中只验证过相等比较（函数 3）。其他比较函数【未知】，待验证；在验证之前，WS 只用于"恰好 N 个生产者、每个只信号一次"的计数。
- **放在读端。** 消费者在本卡轮询：本卡放行 ~1.2 µs，远端 6–8 µs【实验 E04】。
- 生产者的写法：
  - CU：原子加，带 release。
  - SDMA 单生产者：FENCE / FENCE_64B 写绝对值（epoch_base + k）。
  - SDMA 多生产者：ATOMIC add（CPV）。
  - WS 包的 signal 段是原子减，只用于"倒数到 0"的计数，作为单独的一种 signal 类型。
- 一个 signal 独占一条 cache line。16 个相邻字上的原子只有 1.22 M/s【实验 E02，待 E14 确认】。

### 6.2 各类依赖由谁执行

| 依赖 | 执行者 | 说明 |
| --- | --- | --- |
| GEMM tile 完成 → 传输开始 | **SDMA**：预投递 POLL / WS 等 tile 计数 | 已在 collective GEMM 实现；本卡放行 ~1.2 µs；不需要 CU 再投递（省掉每块 ~3 µs 的 doorbell 延迟和 epilogue 里的投递指令） |
| 传输完成 → 下一次传输（多跳、链式、树形） | **SDMA** | 跨卡链无 CU【实验 pingpong】 |
| 整个 GEMM kernel 完成 → 传输 | **SDMA**（最后一个 tile 加计数）或 stream 序（再 launch 一个投递 kernel，多 ~3–5 µs） | 前者要求 GEMM 的 epilogue 支持计数，即现有的钩子 |
| 传输完成 → GEMM 消费 tile | **CU**：tile 开始前在 `Schedule::wait` 里自旋，然后 acquire | SDMA 不能 launch 或放行 wave【源码】。按到达顺序排 tile，可以让自旋大多数时候立即通过 |
| 传输完成 → 一个**未修改的** kernel（外部 GEMM、按 chunk 拆分的 launch） | **CP**：`hipStreamWaitValue64(signal ≥ target)`，然后 launch | SDMA 写后 ~2.2 µs 放行，等待期间不占 CU【实验 streamwait】。粒度是 kernel 边界；多个 stream 并发等待和 graph capture【未知】 |
| 传输完成 → reduce | **CU** | SDMA 只有整数原子，没有浮点算术【源码】 |
| 数据决定的传输大小或目的（EP） | **CU** 生成包，或写间接地址表 + COND_EXE 跳过 | WS 间接地址和 COND_EXE 可用【实验 E04】，见 [08](08-research-opportunities.md) |
| 缓冲复用（对端已读完上一代） | SDMA 等对端的"已释放" signal（远端 6–8 µs），或 CU | 现在 EP 由 CU 自旋实现 |
| 溢出、扩容、形状变化 | **CPU**，只在同步点 | 不进入热路径 |

### 6.3 静态计划：能否"producer tile 完成 → 自动传输 → 释放 consumer tile"

**硬件可行性：可行。**

- POLL / WS 能在 CU 写的计数上等待，并在 ~1.2 µs 内放行【实验 E04】。
- 拷贝和信号在队列内按序执行。
- 消费者通过读端 signal 得知完成。
- collective GEMM 已经这样运行【源码】。

**队列阻塞风险：**

1. **FIFO。** 一个队列卡在等待上时，它后面已经就绪的条目也不能执行。计划必须按预期的就绪顺序排每个队列（与 GEMM 的 tile 顺序一致），互相独立的流放进不同队列。
2. **阻塞队列的全局代价。** 同时阻塞的队列过多会拖慢全卡拷贝（初步 ~1.5×）。现在的 GEMM-RS 在 GEMM 运行期间有 8 个队列阻塞在 POLL 上，按初步数据这可能正在拖慢它自己的拷贝，需要用 E09 确认。计划构建器统计每个时刻最多有几个队列处于阻塞状态，超过 `may_block` 时拒绝或重排。
3. **挂起。** 没有可用的硬件超时。Runtime 用 `≥` 和设备侧 target 避免错过目标值；调试模式下 watchdog 检测停滞（§6.6）。

**实际收益（不夸大）：**

- 相对"tile 完成后由 CU 投递"：每块省 ~3 µs 的 doorbell → 首包延迟，以及 epilogue 里的投递指令。
- 相对现有 Zero：Zero **已经是**预投递，所以统一计划的收益主要是工程上的：
  - 消除相等比较和缺失 acquire 两类隐患；
  - 去掉每次投递的 done FENCE（远端写后 ~4.5 µs 的队列占用）；
  - 可以静态检查死锁和预算；
  - 为 IB 重放留出接口。
- 性能上的增量要靠 E09–E11 量化，现在不能预估。

### 6.4 Epoch

- 每个 context 在显存里有一个 epoch 字。每次 `launch` 由设备侧（launch kernel）加 1，并据此计算本次的所有 target。
- 主机不再持有 epoch，所以设备侧 launch 可以进入 CUDA graph，各 rank 也不需要在主机侧锁步（02 §8 第 7 条）。
- 用 32 位比较时，计数按 epoch 推进，每次启动的增量有上界，`≥` 比较在 2^31 次启动内不会回绕。更长的生命周期需要用 64 位等待（WS），或者定期在同步点上重置。

### 6.5 无死锁规则（计划构建时检查）

建图：节点是计划里的每个条目，以及外部生产者（GEMM tile 组、其他计划）。边有两类：同一队列内的前后顺序，以及 signal 的生产者 → 等待者。

1. **图必须无环。** 计划在各 rank 上由同一份描述生成，所以在一个 rank 上就可以检查整个跨 rank 的图。
2. **外部生产者不能依赖本计划中排在后面的条目。** 例如 GEMM tile 不能等待一个排在它的输入 signal 之后的传输。
3. **同一 grid 内的 tile 之间存在等待时**（GEMM-RS 的本 tile 等对端 partial），被等待的 tile 必须 pid 更小，而且 launch 要保证前进性（pid 顺序派发，或者 grid 不超过驻留上限）。这一条 Runtime 无法静态验证，作为算子契约写入文档（02 §8 第 10 条）。
4. 阻塞预算（§3.2 第 4 条）和 ring 容量（计划的总 DW 不超过 ring）在构建时检查。

### 6.6 推进与 watchdog

- **没有推进线程，也没有常驻 kernel。** 所有推进来自三处：
  1. stream 上的投递（kernel 或主机）；
  2. 预投递的 SDMA 等待；
  3. 消费端的 CU 等待（只在数据晚到时自旋）。
- 稳态传输推进不占 CU。投递 kernel 和消费端等待仍然占用 CU，这正是"payload 不占 CU"与"整个操作不占 CU"的区别（01 §5）。
- **watchdog（调试模式）。** 主机线程定期读取每个 lease 队列的 rptr/wptr，以及相关 signal。停滞超过阈值时，从 ring 里解码 rptr 处的包（等待哪个地址、target 多少、当前值多少）并打印。ring 在可读内存里，这一点可以直接做到。

## 7. 内存与 workspace

| 资源 | 归属 | 说明 |
| --- | --- | --- |
| 队列 ring、rptr/wptr 页、doorbell、写游标 | Runtime | 大小固定（预算 × 4 MiB），与问题规模无关 |
| Signal 池 | Runtime | 每个 context 一段，每个 signal 一条 cache line；放在对称堆里以便对端写入 |
| 对称注册（IPC 交换、每 rank 基址、peer access） | Runtime | `register(heap)` 返回每个 rank 的地址。销毁 **必须** 带集合 barrier 和 stream 同步（修复 `ZeroWorkspace.destroy` 无 barrier，02 §3(e)）。被计划引用时禁止销毁（引用计数） |
| 计划的 IB 缓冲 | Runtime | 每个计划一份（或两份交替），大小 = 计划的 DW 数 |
| bank、staging、routing、partial、out | **算子** | 布局、增长、generation 都是协议的一部分 |
| 每次调用临时分配的 tensor（GEMM-RS 的 stage） | **算子**，Runtime 只提供 `retain(tensor, until=signal)` | 现在 SDMA 在 join 之前异步读它；`retain` 等价于 record_stream 加完成信号 |

**防止变成通用分配器的规则：** Runtime 自己分配的显存只有 ring、signal、IB 三类，总量有上界且与问题规模无关。数据缓冲只能注册，不能由 Runtime 分配。

**不同算子之间的隔离：** context 之间的队列、signal 区间、epoch 字都不相交；对称堆按算子分别注册。

## 8. 代价模型

参数来自 [04](04-experiment-results.md)（MI455X，固件 36150），单位 µs：

| 符号 | 值 | 含义 |
| --- | --- | --- |
| `t_db` | 3.0 | CU doorbell → 首包 |
| `t_host` | ~1.5 | 主机投递往返 |
| `t_pkt` | 0.08 | 每包固定开销（每引擎 ~12.5 M 包/s） |
| `t_sync_r` / `t_sync_l` | 4.7 / 1.4 | 远端 / 本卡写之后的每个同步包 |
| `t_rel_l` / `t_rel_r` | 1.2 / 7 | POLL 在本卡 / 远端 flag 上的放行延迟 |
| `t_cp` | 1.3 (CU 写) / 2.2 (SDMA 写) | flag → `hipStreamWaitValue64` 门控的 kernel 开始 |
| `B_out` / `B_loc` | 1.62 / 1.10 TB/s | 出卡 / 本卡带宽上限，整卡共享（含入卡和其他进程） |

**单队列时间**：`T_q = Σ t_pkt + Σ bytes / B_share + n_sync · t_sync + Σ wait`。整卡时间不小于 `max_q T_q`，也不小于 `总字节 / 1.65 TB/s`。

**分块流水**（每块一个远端信号，Q 个队列在不同引擎上）：一个队列在信号上占用 `t_sync_r` 时，其他队列可以使用带宽。【假设】利用率约为：

```text
U ≈ min(1, Q · (c / B_out) / (c / B_out + t_sync_r))
```

| 块大小 c | c / B_out | 达到 U ≈ 1 需要的 Q |
| --- | --- | --- |
| 256 KiB | 0.16 µs | > 16（16 个队列只有 ~0.5） |
| 1 MiB | 0.65 µs | ~8 |
| 4 MiB | 2.6 µs | ~3 |
| 16 MiB | 10.4 µs | ~2 |

这个模型由 E10 验证。在验证之前，计划构建器的默认规则是：每块 ≥ 1 MiB，并且使用 ≥ 8 个队列；块更小时合并信号（多个块共用一个 signal）。

**小消息**：消息速率 ≤ 引擎数 × 12.5 M/s；字节速率 = min(B_out, 速率 × 大小)。带每条消息一个远端信号时，速率 ≤ 0.2 M/s/引擎【实验 E02】，所以 **signal 必须按批**，一个 signal 覆盖的数据至少约 `t_sync_r × B_out / Q` 字节。

**依赖链的端到端延迟**：

- 跨卡单跳（tile 计数已到 → 数据到达对端并被看到）≈ `t_rel_l + 拷贝 + t_sync_r` ≈ 6–8 µs 加上拷贝时间【实验 pingpong：单程 ~6–7 µs】。
- 经 CU 投递再加 `t_db`。

## 9. 已知限制与风险

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| 阻塞队列的全局代价（初步） | 预投递计划拖慢并发拷贝 ~1.5× | 预算 + 构建时检查；E09 定量；必要时减少同时等待的队列数 |
| POLL 无可用超时 | 契约错误 → 永久挂起 | `≥` 比较、设备侧 target、watchdog；E16 |
| 收发共用引擎的 ~2.7 ms 卡顿（E12 已在真实 AG/A2A 上复现），机制未查清 | 每次调用多 ~2.7 ms | W / S 引擎分类硬规则，每类 ≤ 8 个引擎（§3.2）；E12 后续查机制 |
| 收发不相交时的偶发长尾（4 / 8 队列，2–13 ms） | 尾延迟 | 来源未查清（可能是主机侧），E12 后续 |
| ROCr SDMA 同进程互斥 | 必须先建 Registry；ROCr 退回 CU blit | 初始化顺序；长期共用 thunk（[08](08-research-opportunities.md)） |
| 跨进程共享队列位图 | 多 rank 同卡时预算冲突 | 预算按进程分摊；创建失败时报告，不静默降级 |
| 两个 COPY 之间是否保序未知 | 依赖隐含顺序的协议可能出错 | 需要顺序时显式插 sync 包 |
| 消费侧 acquire 缺失（现有代码） | 偶发读到旧数据 | 统一 `wait_acquire`；E15 |
| 同 grid tile 互等依赖派发顺序 | 驻留不足时死锁 | 写入契约；ZeroMoE 场景下要重新审视 |
| 带宽数字与既有文档不一致 | 代价模型参数可能随驱动或固件变化 | 代价模型参数化；版本记录在 env.log |
| 本研究只有单节点 4 卡 | 结论不覆盖更多 rank 或多节点 | 范围声明 |
