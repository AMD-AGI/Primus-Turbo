# 06 · 推荐的 Runtime 设计（方案 B：lease/context + 静态计划）

本文是设计草案，不是实现。每条规则注明依据。依据来自实验的，标出实验编号；依据还不够的，写明待定的实验（编号见 [03](03-experiment-plan.md)）。

## 1. 范围与非目标

**定位。** Runtime 是一层 SDMA 传输底座加统一的同步约定，不是通信库。

- 它只管四样东西及其生命周期：SDMA 队列、包的编码与写入、信号、对称内存。
- 对外有三个入口：
  - 设备侧内联写包：EP，以及 MoE 的动态部分；
  - 静态计划：collective、融合 GEMM、MoE 的 GEMM 侧依赖；
  - GEMM 钩子与 CP 等待：融合 GEMM、grouped GEMM、不能修改的外部 kernel。
- 通信算法、路由、chunk 划分、数据缓冲都留在算子层。
- 它必须是进程里唯一的 SDMA 队列所有者。每个进程同时最多 16 个活跃队列（§3.1），EP 和 collective GEMM 各自都不超，组合起来就会超。只有统一的所有者才能在组合使用时守住这条线。

| 级别 | 内容 | 使用者 | 状态 |
| --- | --- | --- | --- |
| 基础层 | Registry、队列组（lane）与活跃队列预算；包编码与 `commit`；信号约定与 CU 钩子；对称内存的生命周期；watchdog | 全部 | P1、P2 已完成大部分；lane 和活跃预算替换按类分引擎（§3.2） |
| 计划层 | 条目 + 分配策略；构建时检查；IB 重放；设备侧 epoch；去掉 done FENCE | collective、融合 GEMM | P3 |
| 设备侧补全的计划 | 主机先建计划模板，路由之后由一个小 kernel 在设备上补全大小、地址和 target，再重放 IB | ZeroMoE 的 expert 级流水 | 只有设计（07 场景 C）；等原型证明有收益再实现 |

**Runtime 负责：**

- gfx1250 SDMA 的硬件抽象：包编码、ring、doorbell、内存序；
- 队列的创建与独占借用（lease）；
- 统一的 signal 语义；
- 设备侧和主机侧的投递接口；
- 静态传输计划的构建与校验；
- 对称内存的注册与生命周期；
- 调试用的 watchdog；
- 与语言无关的内存约定：信号的地址、位宽、比较语义和 release/acquire 规则写成内存级约定。FlyDSL、Triton 写的 kernel 不需要包含 C++ 头文件也能参与。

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
- **活跃队列上限：一个进程同时最多 16 个活跃队列**【实验 R1、R3、E12】。
  - 活跃指队列里有没执行完的包，包括阻塞在 POLL / WAIT-SIGNAL 上的；建好但空闲的队列不算。
  - 超出时，多出来的队列要等某个活跃队列变空闲，或者等一次约 2.57 ms 的轮转才开始执行：
    - 17、18、20、24、32 个活跃队列时，最后一个队列每次都晚 2571–2580 µs 开始；
    - 32 个都在拷贝时，它们分成两波执行，总带宽不变。
  - 阻塞的队列不会自己变空闲，所以只要超出就必然卡 2.57 ms，这就是 E12 的卡顿。
  - 不超过 16 时，引擎布局基本没有影响：收发共用引擎与分开引擎的中位数相同，长尾次数相近（R3）。
  - 上限不按卡算，但进程之间也不独立【实验 R1 双进程】：
    - 两个进程合计 24 个活跃队列时没有延迟；
    - 可一旦某个进程占满 16 个，同卡其他进程新投递的队列也要等约 2.57 ms 的轮转。只占 15 个时不会。机制未知。
  - 对设计的含义：
    - 训练里每卡一个进程，预算按进程 16 个即可。
    - 同卡还有别的 SDMA 使用者时，Runtime 占满 16 个会让对方卡 2.57 ms。别的使用者包括同卡的另一个进程，以及打开 `HSA_ENABLE_SDMA=1` 后 ROCr 的拷贝（同进程的 ROCr 队列【推断】也计入这 16 个）。
    - 所以预算要能配置，这种场景下留出余量（例如 15）。
- **闲置后的启动延迟**【实验 R4】：SDMA 闲置约 20–50 ms，且这段时间 CU 在忙时，下一次投递偶尔要等 1–13 ms 才开始执行（每次约 0.3–2%）；整卡闲置或闲置不超过 5 ms 时没有出现。这与队列数、引擎布局无关，Registry 只能在调度层面规避，例如 lane 空闲时定期投一个极小的包，这一点未验证，见 §9。
- KFD 的数量限制（每引擎 6 个、每卡 96 个）【源码/实验 E06】仍然存在，但 16 个活跃队列的上限先到。位图在所有进程之间共享，多进程（例如每卡多个 rank）时要按进程分摊。
- 创建按 `SDMA_BY_ENG_ID` 指定引擎。某引擎满了（ENOMEM）就记录下来，并换到别的引擎，不静默失败。
- **ROCr 共存**：Registry 必须在任何 ROCr SDMA 拷贝之前创建，否则一个队列都建不出来【实验 E06】。先创建时 ROCr 会退回 blit kernel，也就是说 `hipMemcpy` 的 D2D/P2P 改用 CU 执行，需要在文档中说明。长期方案见 [08](08-research-opportunities.md)（共用 thunk）。
- 每个队列：4 MiB ring（uncached 显存，或者主机投递用的主存 ring），rptr/wptr 页，doorbell，以及显存里的写游标。

### 3.2 队列组（lane）、Lease 与 Context

```text
Lane    = { 名字, 一组独占的 Queue（≤ 16）, 设备侧游标数组, 最后投递的 stream }
Context = { device, process group, Lane, 在 lane 中用哪几个队列, signal 区间, epoch 字, 名字 }
```

规则：

1. **独占。** 一个队列同一时间只属于一个 lane。lane 上的投递是串行的，所以每个队列在任一时刻只有一个写者，不需要设备侧原子预留。它替代现在"所有使用者必须在同一 stream 投递"的未强制约定（02 §8 第 4 条）。
2. **同一 lane 上的投递串行。** 同一 stream 上本来就串行；换 stream 投递时，lane 用 event 等上一个 stream（现在 `Lease::order` 的做法，capture 时跳过）。因此同一 lane 上的算子可以复用同一组队列，每个算子都能用满这组队列。
3. **会并发的算子放在不同 lane，所有 lane 的队列数之和不超过 16。** 这是活跃队列预算，在创建 lane 时检查，超出就报错，不静默降级。
   - 默认只有一个 lane，16 个队列，所有 Zero 算子共用。这样永远不会卡，代价是不同 stream 上的 Zero 通信互相串行。
   - 需要并发时显式配置多个 lane，例如通信 stream 上的 EP dispatch 与计算 stream 上的 TP collective GEMM 重叠，可以配成 12 + 4。
4. **算子在 lane 内自己划分队列。** 例如 collective 的 send 用前 8 个、receive 用后 8 个，EP 用全部 16 个。一次 launch 同时活跃的队列数不超过 lane 的大小，由构造保证。
5. **引擎只用来分散。** lane 的队列分到不同引擎上（每引擎 1 个）。
   - 小拷贝的包速率随队列数增长，与队列是否在同一引擎无关【实验 E08 linear】；带宽单引擎即满【实验 E01】。
   - 不再按等待/发送分引擎【实验 R3】。
   - 也不再单独限制阻塞队列数：0–12 个阻塞队列对并发拷贝的带宽和启动延迟都没有影响【实验 E09】，它们只计入 16 个活跃队列。
6. **共用 ring 的前提。** 同一 lane 的所有使用者要用同一种 ring 空间约定（读 rptr）和同一个设备侧游标。collective 现在用"上一次投递的 done FENCE 已执行"判断 ring 有空间，要先去掉（P3）。在那之前，lane 只能在 EP 内部或 collective 内部共用。
7. **lane 的生命周期不短于它的在途投递。** 释放之前要等完成信号，或者做一次 stream 同步。

**P2 修正的实现**（`csrc/runtime/sdma/registry.cuh`，gfx1250，2026-12-15）：先把 lane 做成"投递顺序域 + 队列预算"，物理队列暂不共用。

- **lane = 名字 + 大小 + 投递顺序。** `Lane::order` 就是原来的 `Lease::order` 上移到 lane：同一 lane 上所有 lease 的投递按投递顺序串行，换 stream 时用 event 等上一个 stream（capture 时跳过）。
- **lease 仍然各有自己的队列。** EP 16 个；collective 的 send、receive、gated 各 `num_queues` 个。所以 EP 和 collective 可以放在同一个 lane 上，不需要先统一 ring 空间约定（第 6 条）。物理共用队列留给 P3。
- **检查**，都在创建或投递时报错，不静默降级：
  - Registry 创建时检查所有 lane 合计不超过活跃预算；
  - 每个 lease 不超过所在 lane；
  - 一次 launch 的两个 poster（send 加 receive）合计不超过 lane。
- **配置。**
  - `PRIMUS_TURBO_ZERO_SDMA_LANES`，格式 `名字:队列数,...`，默认 `main:16`。
  - lane 按 owner 选：ZeroEP 用 `ep`，collective 用 `collective`（配置里有这两个 lane 时），其余都用 `main`。
  - `PRIMUS_TURBO_ZERO_SDMA_ACTIVE_QUEUES` 是活跃预算，默认 16，最多 16。同卡还有别的 SDMA 使用者时可以调成 15（§3.1）。
- **默认值。**
  - EP：`min(16, lane)` 个队列，第 i 个在引擎 i % 16。
  - collective：`min(8, lane / 2)` 个队列，send 从引擎 0 起，receive 和 gated 从引擎 8 起。引擎位置只用来分散。
  - 新增绑定 `collective.lane_queues(owner)`，Python 用它取默认值。
- **删除**：`QueueClass`、按引擎区间分类（S 0..7、W 8..15）、`PRIMUS_TURBO_ZERO_SDMA_WAIT_QUEUES`，以及 `Poster` 的 `wait` 参数。每引擎的 KFD 预算（`QUEUES_PER_ENGINE`，默认 4）和 watchdog 保留。
- **"lane 内会阻塞的队列不超过 lane 大小"成立的前提。** lane 本身只排序投递，不等上一个算子的队列执行完。所以这一条依赖使用者的约定：
  - 一次调用的队列放得进 lane；
  - 会等待的队列在调用返回前 join：collective 每次调用在一个 send poster 加一个 receive 或 gated poster 上投递，结束时 join；
  - ZeroEP 的队列只拷贝和发信号，从不等待，会自己变空闲。
  - 因此下一个算子投递时，上一个 EP 的拷贝队列可能还在执行。这时新队列等的是某个拷贝队列变空闲，等待时长受这次拷贝限制，不会是阻塞队列造成的 2.57 ms 轮转。
- **新增的约定：同一 group 的各 rank 按同一顺序在 lane 上投递**，与同一个 communicator 的要求相同。
  - 原因：投递要等 lane 上更早的投递。如果两个算子都要等其他 rank（例如 EP dispatch 的计数交换和一个 collective），而两个 rank 以相反顺序发起它们，就会互相等待，永远完成不了。
  - 这只在跨 stream 时才是新约束。原来 EP 和 collective 各用各的队列，互不排序，所以没有这个要求。
  - 正常的 SPMD 训练按程序顺序发起，满足这条。多线程发起（例如在别的线程里做预取）时要注意。

**被取代的规则（P2 的按类分引擎）。** 下面保留原文作为记录。它把 E12 的卡顿归因于收发共用引擎；R1、R3 证明真正的原因是活跃队列数超过 16，所以 P2 的修正改为 lane 加活跃预算（09 P2）。

6. ~~**等待队列与发送队列不得共用引擎（硬规则）。**~~ 每个引擎只承载一类队列：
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
- ~~`atomic_add64` 统一设置 CPV~~：不改。ROCr 在 gfx12.5 上的 ATOMIC 头没有 CPV（scope [21:20]、temporal_hint [24:22]），Zero 现在的编码就是 scope = SYS，和 ROCr 一致。E18 比较了 Zero 现有写法、ROCr 写法、加 CPV 位、全部不写，在 ATOMIC、FENCE、POLL 上都没有可观测差别【实验 E18】：
  - 缓存和非缓存显存、本卡和对端，CU 一次都没有读不到；
  - 8 个队列各对同一个字做 256 次原子加，总和正确；
  - 可见延迟都在 1.7–1.9 µs；
  - POLL 被普通 store 或 system-scope store 放行，都约 1.3 µs。

  所以编码保持不变。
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

**P3 的实现（2026-12-16，09）**：
- Push 和 Xfer 已经合成一个 `post_block<Items>`（`zero_collective.cu`），Items 就是上表的 Policy。
- 编码仍是 `POLL + COPY + FENCE`。
- chain 仍由主机选择 gfx950 要等哪一次投递。
- EP 投递没有并进来：它和 gfx950 共用代码，而且 Item 是在 dispatch kernel 里动态生成的。

### 4.4 主机侧（L2/L3）

```python
rt  = primus_zero.runtime.sdma(device)                       # QueueRegistry, created on first use
ctx = rt.context("collective_gemm", group, lane="main",
                 queues=range(8, 16))                        # queues 8..15 of the lane + signal range + epoch word (§3.2)
sig = ctx.signals(64)                                        # 64-bit counters; one per cache line where SDMA adds atomically (E14)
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

- `launch` 的默认实现等同于现在的 post kernel：写完整的包序列。几百个包以上的计划改为"补丁 + INDIRECT"【实验 E11】：
  - IB 重放时，每次投递写进 ring 的只有 64 B，投递 kernel 固定约 1.5 µs；直接写 ring 时，256 个包要 3.8 µs，4096 个包要 36 µs。
  - 代价是首包延迟多约 1.9 µs（4.9 对 3.0 µs）。执行时间相同，同一个 IB 重放 100 次都正确。
- 不支持主机投递的 graph capture；设备侧 launch 可以被 capture（epoch 在设备上，见 §6.4）。
- **现状（2026-12-16，P3 计划构建器）**：`primus_zero.collective.plan`。覆盖的算子：
  - AG/RS/A2A collective，包括一跳、bank 的三种模式、RS 和单卡 RS 的本地拷贝；
  - 4 个 collective GEMM，包括 group 版。
  - 计划的组成：每个算子一个 describe 函数 `describe(rank, R, *形状)`，返回这个 rank 一次调用的 `Plan`，里面有两部分：
    - ZeroPusher 投递的列表，每项是方法加参数。地址写成符号：本次调用的 buffer、某 rank 的 bank、某 rank 的 flag 槽、tile 计数器。
    - kernel 的 step，例如 GEMM 的 tile 组和 reduce。每个 step 写明它等哪个信号、读写哪些字节、产生哪个信号。
  - 和上面草图的差别：
    - 不逐个写 `plan.item(...)`，而是沿用 pusher 现有的投递（push、xfers、notify、pull）和它们的 Policy（`per_link`、`blocks`、`order_rot`）。检查时（§6.5）按 post kernel 的映射把每个投递展开成各队列上的条目。packet 仍由原来的代码写出，所以和直接调用逐字相同（见下面的 trace 比对）。
    - `launch` 仍由 post kernel 直接写 ring，IB/INDIRECT 没做。`ctx.wait` 就是原来的 `join`。`retain` 没做，因为 join 是同步的，stage 没有回收问题。
  - 两级缓存：
    - 全局按（describe，形状，R，rank，队列数）缓存。各 rank 的计划一起建、一起检查，每个形状只做一次。
    - 每个 pusher 按（describe，形状，bank 变体）缓存已经解析好 flag 和 bank 地址的位置参数。每次调用只填 buffer 地址，再调用原来的投递方法。
  - 等价性：新旧代码的投递、join 和 kernel 调用逐项比对，gfx1250 1472 例、gfx950 448 例完全相同。所以 gfx950 的行为不变。
  - 主机开销（4 rank，eager）：
    - collective 每次调用少 0.6–1.6 µs，因为不再每次重建 xfer 列表；
    - collective GEMM 多 0.3–0.4 µs，花在查缓存和填地址上；gemm_a2a 持平。
  - GPU 上与 HEAD 交替跑 4 轮，三组中位数分别为 +0.02%、+0.00%、+0.00%。见 `results/mi455x-20261216/plan`。
  - 没覆盖 EP：它的条目是 dispatch kernel 在设备上动态生成的。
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
| SDMA 写 → 本卡或远端 CU 读 | SDMA 拷贝（dst SYS scope）→ FENCE / signal（SYS、CPV）；CU 用 system-scope load 看到信号后 **必须 acquire** 再读数据，包括 TDM load | 【实验】bwcheck；E15：常驻的读者 kernel 看到信号后不 acquire 直接读，87–93% 的轮次读到旧数据，加 agent 或 system scope 的 acquire 后为 0。现有 AG-GEMM / A2A-GEMM 消费侧缺 acquire（02 §7 第 3 条），需要补上 |
| 同队列 SDMA → SDMA | 同一队列内的包按 FIFO 开始执行；sync 包（FENCE、signal、POLL）等前面的写完成后才执行。两个 COPY 之间是否会重叠执行【未知】：需要顺序时插 sync 包 | 【实验】E02（远端写后的 sync 包要 ~4.5 µs，说明在等写完成）、bwcheck |
| SDMA（rank A）→ SDMA（rank B） | A：COPY 到 B → signal 到 B 本地的字；B：预投递的 POLL / WS 等待该字 → 读数据。信号放在读端（B 本地）：比放在写端快 ~2 µs | 【实验】pingpong（功能和延迟）；E15：SDMA → SDMA 的链数据全部正确 |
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
  - WS 包的 wait 段支持 `≥`、`>`、等待开始前已满足的值和 64 位比较【实验 E17】，可以承载同一套 signal。相等比较在值越过目标时会挂住，E17 也复现了这一点。
- **放在读端。** 消费者在本卡轮询：本卡放行 ~1.2 µs，远端 6–8 µs【实验 E04】。
- 生产者的写法：
  - CU：原子加，带 release。
  - SDMA 单生产者：FENCE / FENCE_64B 写绝对值（epoch_base + k）。
  - SDMA 多生产者：ATOMIC add（现有编码，E18）。
  - WS 包的 signal 段是原子减，只用于"倒数到 0"的计数，作为单独的一种 signal 类型。
- **布局按生产者区分**【实验 E14，单次运行】。16 个队列各写一个 signal 时：
  - SDMA 用原子操作写的 signal 要独占 cache line：相邻排列 1.23 M/s，独占 cache line 3.53 M/s，快 2.9 倍。
  - SDMA 用 FENCE 写的 signal 反而是相邻排列更快：本卡 3.23 对 1.23 M/s，对端 2.09 对 1.03 M/s。原因【未知】。
  - 4 个队列时两种布局没有差别。
  - 所以 signal 池按生产者分成两段：原子段每个 signal 一条 cache line，FENCE 段紧排。
- **消费者看到信号后必须 acquire 再读数据**（§5，E15）。CU 侧的 `wait_acquire` 把自旋和 acquire 绑在一起；FlyDSL、Triton 的 kernel 按同样的内存约定实现。
- **现状（2026-12-15 审计，gfx1250）**：除 64 位和 EP 到达字的布局以外，上面的规则现有代码都已满足，没有另建 Signal 类型【源码】：

  | 信号 | 写端 | 读端 | 宽度与回绕 | 布局 |
  | --- | --- | --- | --- | --- |
  | collective flag（int64 槽，`src·64 + chunk`） | SDMA FENCE，写到读端 | SDMA POLL `≥`；CU `spin_until_ge` 后 `acquire_from_engines` | FENCE 只写低 32 位；binding 检查 epoch < 2^32 | 紧排 |
  | collective GEMM tile 计数（int64） | CU：tile 用 system scope 写，`wait_mem_all` 等写完成后 `atomic_add_sys` | SDMA POLL `≥`（12-13 起） | POLL 只比低 32 位；回绕前整组重新开始（`pusher._gate`） | 紧排，一个 GEMM 一组 |
  | poster 的 done（uint32） | SDMA FENCE / CU store | join kernel 处理回绕的 `reached()`；CP join 用 `hipStreamWaitValue32 ≥` | CP join 到 2^30 重新编号（04 R8） | 每个队列一个 |
  | EP 到达字（uint64，`arrive[rank][queue]`） | SDMA ATOMIC add64 | CU `≥`，越过目标则 trap | 64 位 | **紧排**（8 B 间隔） |
  | EP combine 到达字（uint32） | SDMA FENCE（cseq 低 32 位） | CU 带回绕处理的 `≥`，然后 acquire | 有符号差比较 | 紧排 |

  - **没做到的只有"全部 64 位"**：SDMA 的 POLL 只能比较 32 位，所以凡是由 SDMA 等待的信号，都要靠主机检查上限、整组重新开始或处理回绕来兜底，现在每一处都有兜底。改成 64 位要把 SDMA 等待换成 WS 拷贝的 wait 段（E17）或 POLL_MEM_64B（未测），这会改动 collective GEMM 的门控包，换来的只是去掉一个已有检查的上限，暂不做。
  - EP 到达字由 SDMA 原子写，却是紧排的，和 E14 的建议（原子写的独占 cache line）不一致。每个字每次 dispatch 只加一次，E14 测的是每秒信号吞吐，所以对 EP 是否有影响【未知】；这部分代码和 gfx950 共用，没改。
  - 统一成一个 Signal 类型是纯重构，行为不变，还要动和 gfx950 共用的 EP 代码，所以没做。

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
2. **阻塞队列的全局代价。** E09 证明阻塞本身没有全局代价：0–12 个阻塞队列对并发拷贝的带宽和启动延迟都没有影响，E04 的初步 ~1.5× 没有复现。但阻塞的队列计入 16 个活跃队列，而且不会自己变空闲（§3.1）。所以计划构建器检查的是"同时活跃的队列不超过 lane 的大小"，不单独统计阻塞队列数。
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

现状（2026-12-16，gfx1250 的 collective 与 collective GEMM，P3 3c）：

- epoch 字是每个 workspace 的 `EPOCH_FLAG` 槽（`ZeroWorkspace.epoch_addr`）。设备侧模式下，一次调用的所有 kernel（post、reduce、GEMM）用 `e = max(E + 1, floor)`，调用结尾的 `join_call` 存回 e；bank 由 e 的奇偶在设备上选（地址带 `BANKED` 标记）。flag 值和 poll 目标为 0 时代表 e。
- 和原设计的差别：主机仍然持有 epoch，直到第一次被 capture 的调用。此前 eager 调用把 epoch 和投递编号作为值传给 kernel，join 不读写设备字。原因是设备侧读写在每次调用的关键路径上多出约两个内存往返：每个 kernel 都读设备字的版本，小 collective 慢约 2 µs（4 轮中位数 +5.5%，64 KiB–1 MiB 慢 6–15%）。`floor` 是主机对这次调用的 epoch，capture 期间不前进。所以第一次设备侧调用正好接上最后一个 eager 调用，之后 E 总是 ≥ 主机的值，每次调用恰好 +1，bank 奇偶交替不变。
- 投递编号同理：poster 第一次被 capture 后，post kernel 用 `max(seqs[i] + 1, seq)` 编号，join 等设备上的 `seqs`；编号可能跳号，不会重复。CP join 对被 capture 过的 poster 永久关闭（replay 时主机不知道编号）。
- 计数器：gfx1250 的目标改为一次调用的增量，`join_call` 在拷贝完成后清零本次用到的计数器组，不再需要主机累计目标。gfx950 不变（主机累计、相等比较）。
- 限制：capture 前每个形状要先 eager 跑一次；capture 中扩 workspace 或新建队列直接报错；workspace 重建（扩容）后之前捕获的 graph 失效；replay 要在 eager 调用所用的 stream 上；FlyDSL 后端仍按值取 epoch，capture 过之后每次调用会读设备字（同步 stream）。

### 6.5 无死锁规则（计划构建时检查）

建图：节点是计划里的每个条目，以及外部生产者（GEMM tile 组、其他计划）。边有两类：同一队列内的前后顺序，以及 signal 的生产者 → 等待者。

1. **图必须无环。** 计划在各 rank 上由同一份描述生成，所以在一个 rank 上就可以检查整个跨 rank 的图。
2. **外部生产者不能依赖本计划中排在后面的条目。** 例如 GEMM tile 不能等待一个排在它的输入 signal 之后的传输。
3. **同一 grid 内的 tile 之间存在等待时**（GEMM-RS 的本 tile 等对端 partial），被等待的 tile 必须 pid 更小，而且 launch 要保证前进性（pid 顺序派发，或者 grid 不超过驻留上限）。这一条 Runtime 无法静态验证，作为算子契约写入文档（02 §8 第 10 条）。
4. 活跃队列数（同时活跃的队列不超过 lane 的大小，§3.2 第 3、4 条）和 ring 容量（计划的总 DW 不超过 ring）在构建时检查。

现状（2026-12-16，`plan.check`，collective 与 collective GEMM）：

- 建图方式：每个 rank 建出全组所有 rank 的计划，一起检查（每个形状一次）。节点是各 rank 的队列条目和 kernel step。按 post kernel 的映射展开：
  - 条目所在的队列按角色区分（send、gated、recv、local）；
  - 空的 piece 不产生条目，也不带 fence。
- 检查五条：
  - 每个被轮询的 flag 或计数器，在本次调用里都有生产者；否则那个队列会永远等下去。
  - 没有信号有两个生产者。轮询用 `≥`，第一个生产者就会放行。
  - 第 1 条：等待图无环。边有两种：同一队列上相邻的条目，信号的生产者到轮询者。
  - 第 2 条：GEMM 的 tile 组作为 step 参与建图，所以由无环检查覆盖。
  - 新增一条：同一段字节的两次访问，只要其中一次是写，就必须有一条信号路径把它们排序。只靠队列顺序不算：同一队列上前一个拷贝的写，不保证在后一个拷贝开始前完成，所以按保守处理。
- 第 3 条仍然只是算子契约。
- 第 4 条没有放进计划：ring 容量和 lane 内的队列数，由 post kernel 的主机检查在每次投递时做（C++）。
- 范围只限一次调用之内。跨调用的复用（两次调用之后重用同一个 bank，join 之后重用 `x`/`out`）由 epoch 和 join 保证，不在计划里检查。
- 测试：`test_zero_plan.py`（只在主机上跑）。
  - 所有算子在 2、3、4、8 rank 和两种架构下都通过；
  - 故意改坏的计划都被拒绝：缺生产者、同一 flag 被写两次、等待环、跨 rank 的环、读的时候没有信号、GEMM 读错 chunk、两次写重叠。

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

**分块流水**（每块后面跟一个远端信号，Q 个队列）：一个队列在信号上停住时，其他队列可以使用带宽。利用率约为：

```text
U ≈ min(1, Q · (c / B) / (c / B + t_chunk))
```

- E10 拟合出 `t_chunk` ≈ 8 µs：单队列时，64 KiB 到 1 MiB 的块每块都多占约 7.9–8.0 µs。这比 E02 的 `t_sync_r` = 4.7 µs 大，差别的来源【未知】。
- 同一引擎上的多个队列可以互相重叠这段时间（E08：1/2/4 个队列的远端 FENCE 速率分别是 0.13/0.26/0.52 M/s，同引擎和不同引擎相同）。
- 模型是上界，实测比它低 10–20%。

E10 实测：256 MiB 发往一个对端，每块一个远端 FENCE，单位 GB/s；没有 FENCE 时约 1570 GB/s。

| 队列数 \ 块大小 | 64 KiB | 256 KiB | 1 MiB | 4 MiB | 16 MiB |
| --- | --- | --- | --- | --- | --- |
| 1 | 8.3 | 32.2 | 121 | 387 | 840 |
| 4 | 33.1 | 129 | 472 | 1099 | 1373 |
| 8 | 64.9 | 250 | 862 | 1274 | 1482 |
| 16 | 128 | 481 | 1232 | 1489 | 1517 |

计划构建器的默认规则：每个远端信号覆盖的数据不少于约 `B · t_chunk / (Q − 1)`。8 个队列时约 1.7 MiB，16 个队列时约 0.8 MiB；块更小时让多个块共用一个 signal。要接近满带宽，需要 4 MiB 块配 8 个以上队列，或 1 MiB 块配 16 个队列。

**小消息**：消息速率 ≤ 引擎数 × 12.5 M/s；字节速率 = min(B_out, 速率 × 大小)。带每条消息一个远端信号时，速率 ≤ 0.2 M/s/引擎【实验 E02】，所以 **signal 必须按批**，一个 signal 覆盖的数据至少约 `t_sync_r × B_out / Q` 字节。

**依赖链的端到端延迟**：

- 跨卡单跳（tile 计数已到 → 数据到达对端并被看到）≈ `t_rel_l + 拷贝 + t_sync_r` ≈ 6–8 µs 加上拷贝时间【实验 pingpong：单程 ~6–7 µs】。
- 经 CU 投递再加 `t_db`。

## 9. 已知限制与风险

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| ~~阻塞队列的全局代价~~ | E09：0–12 个阻塞队列没有全局代价 | 只计入活跃队列预算 |
| POLL 无可用超时 | 契约错误 → 永久挂起 | `≥` 比较、设备侧 target、软件 watchdog。E16：retry 设为 0xfff 表示不超时；设成会超时的值时，POLL 并不会被跳过，队列约 200 ms 后（最长约 950 ms）从 POLL 之前重新执行，所以硬件超时不能用 |
| 活跃队列超过 16 时约 2.57 ms 的卡顿（E12 的卡顿，机制由 R1、R3 查清） | 每次调用多约 2.6 ms；组合使用时最容易触发：EP 16 个队列加 collective 收发各 8 个 | lane 加活跃预算（§3.2），创建时检查。上限按进程计数，但某进程占满 16 个时同卡其他进程也会卡（R1 双进程），同卡有别的 SDMA 使用者时预算留余量 |
| SDMA 闲置后第一次投递偶发的启动延迟（4/8 队列下的长尾，R4） | SDMA 闲置约 20–50 ms 且期间 CU 在忙时，门铃之后过 1–13 ms 才开始执行：单进程每次约 0.3–2%，真实 AG/A2A 每卡每次约 1–2%。训练里通信前通常正是这个状态，所以会进入训练步的尾延迟。机制未知（【假设】电源管理的状态切换） | 训练步基线看步时的最大值和分布。紧挨着通信预热只会把延迟挪走。候选规避（未验证）：lane 空闲时每 1–2 ms 投一个极小的包，不让 SDMA 闲置；或提前足够久预热；或调整系统电源设置 |
| ROCr SDMA 同进程互斥 | 必须先建 Registry；ROCr 退回 CU blit | 初始化顺序；长期共用 thunk（[08](08-research-opportunities.md)） |
| Registry 之外的 SDMA 使用者（Primus-Turbo FlyDSL 融合 GEMM 的 `hipMemcpyBatchAsync` 投递） | `HSA_ENABLE_SDMA=0` 下这些拷贝改由占 CU 的 blit kernel 执行；打开 ROCr SDMA 时，它的队列不经过 Registry，会和 Zero 抢 KFD 的队列位（E06），是否计入 16 个活跃队列【未知】 | 改用 Runtime 的主机投递入口（E03） |
| 跨进程共享队列位图 | 多 rank 同卡时预算冲突 | 预算按进程分摊；创建失败时报告，不静默降级 |
| 两个 COPY 之间是否保序未知 | 依赖隐含顺序的协议可能出错 | 需要顺序时显式插 sync 包 |
| 消费侧 acquire 缺失（现有代码） | 读到旧数据：E15 的常驻读者 87–93% 的轮次读到旧数据 | 统一 `wait_acquire`，单独提交修复 |
| 同 grid tile 互等依赖派发顺序 | 驻留不足时死锁 | 写入契约；ZeroMoE 场景下要重新审视 |
| 带宽数字与既有文档不一致 | 代价模型参数可能随驱动或固件变化 | 代价模型参数化；版本记录在 env.log |
| 本研究只有单节点 4 卡 | 结论不覆盖更多 rank 或多节点 | 范围声明 |
