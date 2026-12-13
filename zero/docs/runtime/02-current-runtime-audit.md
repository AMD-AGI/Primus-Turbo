# 02 · 现有 Zero Runtime 审计

范围：`zero/csrc/{runtime,ep,collective,collective_gemm,gemm,pytorch}`、`zero/python/primus_zero/{runtime,collective,collective_gemm,ep,gemm}`，基线为 `refactor/zero-subproject` 09661555。路径均相对 `zero/`。

方法：

- 只读源码，不按文件名推断角色。初稿由子代理逐行阅读写成，关键结论（9 个 doorbell 位点、ATOMIC 包缺 CPV、EP 队列键、collective 引擎划分、AG-GEMM 消费侧没有 acquire、GEMM-RS 每次调用分配 stage、workspace 销毁不带 barrier、recv poster 起始引擎）已逐条对照源码复核。
- 标"推断"的是从代码推出、代码里没有写明的。
- 实验结果对源码注释的修正见 §6。

## 1. 共享原语

| 原语 | 事实 | 位置 |
| --- | --- | --- |
| `DeviceQueue` | `{ring, ring_bytes, wptr, doorbell, rptr, w}`；`w` 是**显存里**的单调字节游标，只由投递 kernel 推进 | `csrc/runtime/sdma/sdma_queue.cuh:36-46` |
| `SdmaQueue` | ring：`hipExtMallocWithFlags(uncached)` 并清零；rptr/wptr：4 KiB `hipHostMallocCoherent`（`ptrs_`、`ptrs_+8`）；`hsaKmtCreateQueueExt(node, SDMA_BY_ENG_ID, 100, NORMAL, engine, …)`；析构直接 `hsaKmtDestroyQueue`，不检查排空 | `sdma_queue.cuh:59-88` |
| `QueuePool` / `queue_pool(owner, device, engines, ring_bytes)` | 进程级静态 `map<(owner, device, engines), weak_ptr>` 加锁；键相同就复用（要求已有 ring ≥ 请求）；析构先 `hipDeviceSynchronize` 再销毁队列 | `sdma_queue.cuh:166-208` |
| gfx1250 重载 | 引擎 `(first_engine + i) % 16` | `sdma_queue.cuh:212-218` |
| packets（gfx1250） | `put_copy_linear`（7 DW，src/dst SYS scope）、`put_fence`（4 DW，CPV + L2 BYPASS）、`put_poll_regmem`（6 DW，CPV，retry 0xfff）、`put_atomic_add64`（8 DW，**没有 CPV 位**）；包可跨 ring 末尾，不补 NOP；`kMaxCopyLinearBytes = 64 MiB` | `csrc/runtime/sdma/gfx1250/packets.cuh:22-81` |
| 内存序（gfx1250） | `release_to_engines()` = system-scope release fence；`acquire_from_engines()` = agent-scope acquire | `csrc/runtime/arch/gfx1250/arch.cuh:24-38` |
| 同步工具 | `load_sys` / `store_sys` / `atomic_add_sys`、`reached()`（u32 回绕安全比较）、`spin_until_ge`（`s_sleep(1)`，10 s 超时报告） | `csrc/runtime/sync/sys_sync.cuh:18-74` |
| `SymmetricMemory` | 每 rank 一个 `hipMalloc`（或 uncached）堆；`all_gather_object` 交换 IPC handle 后打开 peer 的堆 | `python/primus_zero/runtime/symm_mem.py:63-148` |

绑定是普通 pybind11 子模块 `ep / collective / gemm / collective_gemm`（`csrc/pytorch/bindings.cpp:22-120`），**没有 `torch.library` 注册**，全部在 `getCurrentCUDAStream()` 上执行。

## 2. 九个算子的调用链与资源

9 个算子都存在。独立 A2A 只支持均匀切分（`collectives.py:179-182`），没有 all-to-all-v。

### 2.1 EP dispatch / combine（`ZeroEPPool`）

| 项 | dispatch（+ wait） | combine（post + final） |
| --- | --- | --- |
| 调用链 | `pool.py:815` `zero_ep_dispatch` → `ZeroEPPool.dispatch` `:435` → `Engine::dispatch` `csrc/pytorch/zero_ep.cpp:97` → `zero_ep::dispatch` `csrc/ep/zero_ep.cu:341` → `dispatch_kernel`（route 块 + post 块，`csrc/ep/dispatch.cuh:178`）→ `post_rows` `csrc/ep/gfx1250/post.cuh:29-212`；wait：`counts_kernel` → **主机同步** `int(offs[-1])` `pool.py:497` → `local_copy_kernel` + `wait_kernel`（`csrc/ep/wait.cuh:115-176`）→ `release_kernel` | `pool.py:870` → `combine_post` `zero_ep.cu:429` → `combine_kernel`（Q 个 post 块 + reduce 块，`csrc/ep/combine.cuh:430`）→ `combine_final_kernel` `:570` → release |
| 队列 | 构造时 `queue_pool("zero_ep", dev, Q, ring)`（`csrc/ep/gfx1250/queues.cuh:83-86`），**键里没有 group 名**：进程里所有 EP pool 共用这 16 个队列 | 同左 |
| 引擎 | 队列 i → 引擎 i % 16，默认 Q=16 | 同左 |
| 写 ring | CU：每队列一个 256 线程块并行写 `put_copy_linear`（每行）、元数据拷贝、`put_atomic_add64` 到达计数；EP 自己的 `kMaxCopyBytes = 4 MiB`（`csrc/ep/common.cuh:36`） | `put_copy_linear`（连续 token 段）+ `put_fence` 每 (source, phase) |
| ring 空间 | **轮询 rptr**：`while (w + bytes - load_sys(q.rptr) > ring_bytes)`（`post.cuh:75-77`）；主机不检查 bytes ≤ ring | 同（`combine.cuh:266-279`） |
| doorbell | `post.cuh:178`（>256 行时先敲一次）、`:209` | `combine.cuh:352`、`:376`、`:386` |
| 依赖 | 生产者：stream 序；跨 rank：CU 自旋等对端释放上一代缓冲、跨 xGMI 写计数矩阵、自旋等各 rank 计数（`dispatch.cuh:49-63`、`:141-148`）；消费者：SDMA 原子加到 staging 的到达字，`wait_kernel` 自旋 | reduce 块写 partial 后打 tag，**同一 grid 的 post 块自旋等 tag**（`combine.cuh:295-302`）；final 自旋 `carrive` |
| 缓冲 | 对称：routing ×4（uncached）、staging ×2（gfx1250 行 cached、信号 uncached）；按 generation 复用 | 对称 combine 接收区 `2·R·Tmax·(row+4K)`（uncached）；partial 在 torch |
| CU 角色 | `dispatch_kernel`、`counts_kernel`、`local_copy_kernel`（≤5/8 CU）、`wait_kernel`（1 + ≤5/8 CU，**整个传输期间忙等**）、`release_kernel` | reduce 块、post 块（自旋）、final 块（自旋） |
| 并发 | 所有 EP pool 共享队列和显存里的 `DeviceQueue.w`，**必须在同一 stream 投递**（`sdma_queue.cuh:163-165`），没有任何强制 | 每个 pool 同时只能有一个 combine 处于 post 与 final 之间 |

### 2.2 独立 collective：AG / A2A / RS（gfx1250 only）

| 项 | AG / A2A | RS |
| --- | --- | --- |
| 调用链 | `collectives.py:262 / 279` → `_gather_like` `:165` → `ZeroPusher.xfers` `pusher.py:252` → `Poster::post_xfers` `csrc/pytorch/zero_collective.cpp:133` → `post_xfers_pair` `csrc/collective/zero_collective.cu:453` → `xfer_kernel<<<Qs+Qr,64>>>` → `xfer_block` `:172-239`；`join` → `join_kernel<<<1,16>>>` | `collectives.py:294` → send-only `xfer_kernel` + `reduce_kernel`（`csrc/collective/gfx1250/zero_reduce.cu:101-148`）+ join |
| 队列 | send poster `"zero_collective/<g>"` 引擎 0..7；recv poster `"zero_collective_recv/<g>"` 引擎 `num_queues % 16`..（默认 8..15），惰性创建；`assert num_queues <= 8`（`collectives.py:171-175`） | 只用 send，0..7 |
| 包 | `[POLL] → COPY（按 64 MiB 拆）→ FENCE` 每段，最后 `FENCE(done[i], seq)`；两跳 push：send 写对端 bank 并 FENCE 对端 flag，recv `POLL ≥ epoch` 后 bank → out；pull 与一跳模式见初稿 | send：本 rank 的行 → 对端 bank，FENCE 对端 RS flag |
| ring 空间 | **done FENCE**：块先等 `reached(done[i], seq-1)`（`zero_collective.cu:186-189`）；主机检查 `items·worst + fence ≤ 4 MiB`（`:425-434`）；空队列由 CU 直接写 done，不敲 doorbell（`:201-205`） | 同 |
| doorbell | `zero_collective.cu:236`（Xfer，**裸** `__builtin_amdgcn_fence`，绕过 arch 层） | 同 |
| 依赖 | 接收端是 SDMA POLL，CU 不在数据上等；完成由 `join_kernel` 自旋 `done[]` | 消费者是 CU：`reduce_kernel` 每 chunk `spin_until_ge` 后 acquire（`zero_reduce.cu:86-97`） |
| 缓冲 | `ZeroWorkspace`：每 group 一个对称堆 = 1.5 MiB flag + 2 个 bank（cached），bank `epoch & 1`，按需几何增长（集合操作） | bank `(R−1)·S` |
| CU 角色 | `xfer_kernel`（16×64）、2×`join_kernel` | + `reduce_kernel`（≤192×512，每 chunk 自旋） |

### 2.3 collective GEMM（gfx1250）

| 项 | AG-GEMM | GEMM-RS | A2A-GEMM | GEMM-A2A |
| --- | --- | --- | --- | --- |
| 入口 | `collective_gemm/ops.py:126` | `:257` | `:436` | `:533` |
| 投递 | `ZeroPusher.push` → `Poster::post_pieces` → `post_kernel<<<Q,64>>>` → `post_block`（`zero_collective.cu:85-142`） | 同，`counter_add = tiles_per_chunk` | 同，`blocks` 不均匀分段 + `order_rot` | send：`notify`（POLL 计数 + FENCE 对端 flag，无拷贝）；recv：`pull`（POLL 自己的 flag ≥ epoch → 从对端 bank 拷贝） |
| 包 | COPY + FENCE(flag) 每片，无 POLL | **`POLL(counter == 主机目标)` → COPY → FENCE** | COPY + FENCE | 见上 |
| 引擎 | send 0..7（`ops.py` 不限制 `num_queues`） | 0..7 | 0..7（stagger 要求 Q ≥ peers） | send 0..7 + recv 8..15；传 16 会让两者都落在 0..15（推断） |
| GEMM 侧契约 | 对端 tile 主循环前 `spin_until_ge(flags[src·64+chunk], epoch)`（`csrc/collective_gemm/schedule.cuh:79-85`）——**之后没有 acquire fence 就发 TDM load**（未明） | 对端 tile：system-scope store → `wait_mem_all` → `atomic_add_sys(counter)`（`epilogue.cuh:36-47`）；本 tile 在 epilogue 自旋等对端 partial（同一 grid，依赖 pid 顺序调度） | wave 1 在每个对端段的第一个 K 块前自旋（`operand.cuh:90-95`） | GEMM 内无 CU 等待 |
| doorbell | `zero_collective.cu:139`（Push） | 同 | 同 | 同（两组块） |
| 每次调用分配 | `out` | **`stage = torch.empty((R−1)·M, N)`**（`ops.py:299`），SDMA 在 join 前异步读 | `out` | `out`（stage = 自己的 bank） |

**结论（源码）**：生产者 tile → SDMA → 消费者 tile 的"依赖驱动传输"在 AG/RS/A2A GEMM 里**已经实现**：

- 预投递 POLL 在 GEMM 写的 tile 计数上；
- GEMM 运行期间 SDMA 自己放行、拷贝、FENCE；
- CU 只在启动投递、join 和消费侧读 flag 时参与。

## 3. 技术债核实

| 债务 | 结论 | 细节 |
| --- | --- | --- |
| (a) 9 个 doorbell 位点 | **属实，正好 9 个** | `ep/gfx1250/post.cuh:178, 209`；`ep/combine.cuh:352, 376, 386`；`ep/gfx950/post.cuh:149, 174`；`collective/zero_collective.cu:139`（Push）、`:236`（Xfer，裸 fence）。都是线程 0 在块级 fence + `__syncthreads` 之后 `store_sys(wptr)` → fence → `store_sys(doorbell)`，wptr 和 doorbell 写同一个字节值。没有共用的 `ring_doorbell()`，有 5 种不同的游标写法；CPU 从不写 wptr 或 doorbell |
| (b) 两套 ring 空间约定 | **属实** | EP：轮询 KFD rptr（主存），一个队列上可以有多次投递在途，主机不检查；collective：等自己的 done FENCE（显存 uncached），每个 Poster 一次只有一次投递在途，主机检查 ≤ 4 MiB。隐患：done 字属于 Poster，ring 属于 pool，同键的两个 Poster 交错投递会互相覆盖（推断）；`post_pair`、`post_xfers` 的 chain 记账不一致（`zero_collective.cu:403-404`、`:446-462`，目前没有调用方触发） |
| (c) 没有引擎仲裁 | **属实** | EP 在 0..15、collective send 在 0..7、recv 在 8..15，每个 gfx1250 引擎上同时有 EP 和 collective 的队列；没有跨 owner 的计数和负载感知；EP 的键没有 group 名；ROCr 的 SDMA 也是不受协调的使用者（EP 只打印警告） |
| (d) Push 与 Xfer 重叠 | **属实，两者都在用** | Push 服务 4 个 collective GEMM，Xfer 服务独立 collective。done 等待、包发射、done FENCE + doorbell 尾、kernel 封装、参数检查、launch/pair、binding 状态机都各有一份，`zero_collective.cu` 486 行里约 180 行、binding 232 行里约 100 行是平行实现（推断）。Push 相当于 Xfer 加上 `blocks`、`per_link/order_rot`、chain |
| (e) 对称内存 / workspace 生命周期 | **多处属实** | `ZeroWorkspace.destroy` 调 `symm_mem.destroy()` 不带 `barrier=True`（`workspace.py:98-104`）；`SymmetricMemory.__del__` 无 barrier；`zero_symmetric_empty` 永不释放；workspace 变化时旧 pusher 不显式销毁；bank 复用靠协议（所有 rank 同序 + 每次 join）；集合式扩容在各 rank 形状不同时会挂（推断）；epoch/generation 是主机 Python 状态，只有独立 collective 拒绝 graph capture；`stage` 每次调用分配、SDMA 异步读 |
| (f) collective 与 GEMM 耦合 | **属实，契约在 Python 和 C++ 各写一遍** | flag 槽布局 `src·64 + chunk`（`kMaxChunks = 64` 与 `MAX_CHUNKS = 64` 重复）；flag 是 int64 但 FENCE 只写低 32 位（要求 epoch < 2^32，binding 有检查）；bank 布局、chunk 几何、tile 顺序、计数目标 `tiles_per_chunk` 都要两边一致；**SDMA 用相等比较 POLL 主机算出的绝对目标，不一致就永久挂起**（retry 0xfff）；`gemm/epilogue.cuh` 也依赖 `sdma::store_sys` |

## 4. 资源表（gfx1250 默认）

每个队列：4 MiB uncached 显存 ring、4 KiB 主存 rptr/wptr 页、48 B `DeviceQueue` 槽。

| 算子 | 队列 / 引擎 | 主存 | 显存（workspace / flag） | 每次调用的 CU kernel | 每次调用分配 |
| --- | --- | --- | --- | --- | --- |
| EP dispatch | 16 / 0..15（所有 EP pool 共享） | 16×4 KiB | 对称 routing ×4、staging ×2 + 信号；本地 scratch | dispatch、counts、local_copy、wait（≤5/8 CU 忙等）、release；1 次主机同步 | torch `out/lens/offs`、`permuted_probs` |
| EP combine | 同上 | 同上 | 对称 combine 接收区 + 控制字；partial（torch） | combine（post 块自旋）、final（自旋）、release | `out`、`grad_probs` |
| AG / A2A | 8 send（0..7）+ 8 recv（8..15） | 16×4 KiB + done | 1.5 MiB flag + 2 bank（每段默认 ≤1 GiB） | xfer（16×64）、2×join | `out` |
| RS | 8 send | 8×4 KiB + done | bank `(R−1)·S` | xfer、reduce（≤192×512 自旋）、join | `out` |
| AG-GEMM | 8 send | 同上 | bank `R·M·K·2` | post（8×64）、GEMM（对端 tile 自旋）、join | `out` |
| GEMM-RS | 8 send | 同上 | bank `R·M·N·2` + int64 计数 | post、GEMM（本 tile 自旋）、join；引擎在 POLL 里等 | **stage `(R−1)·M·N`** |
| A2A-GEMM | 8 send | 同上 | bank `R·M·K·2` | post、GEMM（wave 1 中途自旋）、join | `out` |
| GEMM-A2A | 8 send + 8 recv | 16×4 KiB + 2×done | bank `(R−1)·M·N·2` 兼 stage | 成对 post（16×64）、GEMM、2×join | `out` |

## 5. 模块依赖

```mermaid
flowchart TB
  subgraph PY["python/primus_zero"]
    symm["runtime/symm_mem.py"]
    ep_pool["ep/pool.py"]
    ws["collective/workspace.py"]
    push["collective/pusher.py"]
    coll["collective/collectives.py"]
    cg["collective_gemm/ops.py"]
  end
  subgraph CPP["csrc"]
    ep["ep/"]
    co["collective/zero_collective.cu (Push + Xfer)"]
    cgk["collective_gemm/"]
    gm["gemm/"]
    subgraph RT["runtime/"]
      sdma["sdma/sdma_queue.cuh"]
      pkt["sdma/gfx1250/packets.cuh"]
      sync["sync/sys_sync.cuh"]
      arch["arch/gfx1250/arch.cuh"]
    end
  end
  KFD[("libhsakmt.a (static) / KFD")]
  ep_pool --> symm
  coll --> push --> ws --> symm
  cg --> push
  ep_pool --> ep
  push --> co
  cg --> cgk --> gm
  cgk -->|"仅常量 kMaxChunks"| co
  ep --> sdma & pkt & sync & arch
  co --> sdma & pkt & sync & arch
  gm --> sync
  sdma --> KFD
```

EP 和 collective 在 `runtime/` 之上**不共享任何代码**，Python 侧也只共享 `runtime`。

## 6. 源码注释与实验的对照

| 注释 / 设计假设 | 位置 | 实验结果 |
| --- | --- | --- |
| "a queue polling for a peer holds its engine until the scheduler's time slice ends"，并据此限制 `num_queues ≤ 8`、收发分到两组引擎 | `collectives.py:171-172` | **现象成立，限制要保留**。隔离实验里 1–4 个队列 POLL 时，同引擎其他队列 2.7–4.6 µs 内开始执行（E04 hol，被测队列晚 20 µs 敲 doorbell）；但真实 AG/A2A 关掉断言后，收发共用引擎时每次调用多 ~2.7 ms，`num_queues = 16` 时几乎每次都卡（E12）。"占到 time slice 结束"这个机制没有被证实（E12 后续）。另外 4–6 个阻塞队列会让全卡并发拷贝慢 ~1.5×（初步） |
| "Queues sharing an engine add no throughput" | `pool.py:275-276` | 成立，而且更强：**单个引擎就是整卡上限**（E01） |
| "Polling rptr (host memory) would add a PCIe round trip to every post" | `zero_collective.cu:23` | 方向正确，但实测代价不大：rtt 实验里完成字放主存（引擎写主存、CU 读主存）比放显存只慢 ~0.4 µs。CU 轮询 rptr 本身没有单独测 |
| 远端 FENCE "holds the engine for a round trip (~4 us)" | `packets.cuh:48` | 成立：远端拷贝后接 FENCE/signal/POLL 均 ~4.5–5 µs/个（E02 rate） |
| 本卡拷贝 ~920 GB/s、push ~470 GB/s/链路 | `docs/collectives/DESIGN.md:11-12` | 本研究为 1.10 TB/s 本卡、1.62 TB/s 出卡（与 peer 数无关）；差异原因【未知】 |
| ROCr SDMA 与 Zero 共存只需警告 | `pool.py:290-295` | **同一进程互斥**：ROCr 先建 blit 队列后 Zero 建队列失败（错误 3）；反过来 ROCr 退回 blit kernel（E06 qcap） |

## 7. 未明项

1. rptr/wptr 是否就在传给 KFD 的主存页里：实验里主机直接读写这两个地址都生效（host_post、wrap），**基本确认**是。doorbell 由 thunk 映射，对 CPU 和 GPU 都可写。
2. `put_atomic_add64` 不带 CPV 时 BYPASS 是否生效（EP 到达字用 system-scope load 读）。生产代码在用、没有报告错误，但没有专门验证。**补充（P1）**：上面的说法依据 amdgpu 的 7.1 头（cache_policy [22:20] + cpv [24]）。ROCr 在 gfx12.5 上用 `BlitSdmaV6`（scopeFields），ATOMIC 头是 scope [21:20]、temporal_hint [24:22]，没有 CPV，`BuildAtomicCommand` 只写 scope = SYS；Zero 的 `3 << 20` 正好就是 scope = SYS，和 ROCr 一致，按这个布局置位 24 反而是写 temporal hint【源码】`amd_blit_sdma.cpp:3199-3213`、`sdma_registers.h:1213-1278`。同样按 ROCr：FENCE 的 cpv 位 28 是 temporal hint，ROCr 另写 mtype = 3、sys = 1；POLL_REGMEM 的 scope 在 DW5 [29:28]，Zero 没写，头里的 cache_policy / cpv 是保留位。哪种布局对，由 E18 实测（EP 的到达字在 uncached 的 signal pad 里，所以现状不受影响）。
3. AG-GEMM / A2A-GEMM 消费侧在 `spin_until_ge` 之后没有 acquire fence 就发 TDM load，正确性依赖 SDMA 写绕过 L2 和 TDM 不命中旧行。
4. EP combine 是否可能超出 EP ring（主机侧没有上界检查）。
5. 有包在途时销毁队列是否安全：只有 `hipDeviceSynchronize`，没有排空检查。实验里异常退出的进程留下卡住的队列，KFD 回收干净（E07）。
6. EP 和 collective GEMM 是否打算支持 CUDA graph capture。
7. `AG_HEAD_FLAG_REGION = 2` 在 `python/` 里没有引用，可能属于外部 FlyDSL 后端。

## 8. 对统一 Runtime 的十条启示

1. **只有队列原语，没有投递 API**：9 个位点手写"预留 → 写包 → release → wptr → fence → doorbell → 更新 w"，应收敛成一个设备侧 `reserve / commit` 接口，arch fence 放在里面。
2. **两套互不兼容的 ring 空间约定**：要么每个队列只用一套，要么让队列自己持有完成字，所有使用者都能看到。
3. **没有引擎/队列仲裁**：需要每卡一个队列分配器，知道哪些队列会阻塞，遵守每引擎 6 个、整卡 96 个的预算（跨进程共享），键里要有进程组。（P2 在 gfx1250 上以 Registry 实现，预算是进程内的；跨进程分摊未做。）
4. **单 stream 不变量到处依赖、无处强制**：要么把队列集绑定到 stream，要么改为设备侧原子预留。（P2：lease 记录上一次投递的 stream，换 stream 时用 event 等待。）
5. **完成信号五花八门**（EP 原子到达字、EP combine FENCE ≥ cseq、collective FENCE 写 int64 槽的低 32 位、done FENCE seq、gfx950 进度字），消费侧至少 4 种自旋写法。需要统一的 signal 描述（地址、位宽、比较、epoch 语义、scope）。
6. **生产者 → SDMA 门控依赖主机算出的相等比较目标**：契约应由 Runtime 持有（设备侧计算目标、≥ 比较、带 epoch 的计数、引擎侧等待的超时诊断）。
7. **主机侧 epoch/generation** 阻碍 graph capture，并强制各 rank 锁步。
8. **两套对称内存体制**加生命周期漏洞（无 barrier 销毁、永不释放、集合式扩容、每次调用的 stage）。P3 已修 gfx1250 的 workspace 销毁（`barrier=True`）；stage 复核后不是正确性问题（`join` 等到拷贝完成），见 09 的 P3 进度。
9. **Push / Xfer 重复**：一个扩展了 `blocks`、`per_link`、chain 的 Xfer 描述可以替代两者，EP 投递也可以建在同一个 reserve/commit 核心上。
10. **融合 kernel 里的隐含调度/驻留假设**（同 grid 内的块互相自旋、EP wait 占 5/8 CU 忙等），CU 侧等待应成为显式、有预算的资源。
