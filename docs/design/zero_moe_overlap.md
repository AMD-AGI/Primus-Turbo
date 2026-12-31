# ZeroMoE 的传输与 GEMM 重叠：机制、stream 上的执行、实测重叠率

基于 `optimize/zero_ep_grouped_gemm_gfx1250` 的 a54b12fb。4× MI455X（gfx1250），EP4，E = 256，K = 8，H = 7168，F = 2048，
BF16。带图的版本：`docs/design/zero_moe_overlap.html`。

## 0. 摘要

- **重叠发生在 CU 和 SDMA 引擎之间，不在两个 kernel 之间。**一个 MoE 层只用一条 stream。发包 kernel 把 SDMA 包写进
  16 个队列，约 50 µs 就结束；之后跨卡搬行全部由引擎在后台完成，GEMM 在 CU 上同时运行。两者只靠内存里的标志字同步：
  GEMM 轮询"chunk 字"等数据落地，或者每写完一个 m-block 就给计数器加一，放行引擎搬这块数据。没有第二条 stream，也
  没有 host 同步（唯一例外：forward 的 `placed_recv` 要在 host 上读接收行数）。
- **重叠率 = (serial − fused) / 串行的传输段**，即重叠相比"先搬完再算"省下了多少搬运时间。串行的传输段和 GEMM 段
  在持续运行的串行循环里用 event 直接量（§4.1）。9 个 shape（T = 2048 / 4096 / 8192 × uniform / router / hot）下，
  一层 forward + backward 的重叠率是 **45–52%**（fwd 42–51%，bwd 44–55%；按传输段最长 / 最短的 rank 算是 43–55%）。
  每层串行里的传输段 1.5–5.9 ms，其中 0.8–3.1 ms 没有藏住（§4）。
- **没藏住的部分有两个来源，各占一半左右**（下面的数字是一层，T = 2048 / T = 8192，uniform）。融合路径的 stream
  上几乎没有空等（kernel 之间的空隙 ≤ 20 µs）：
  1. 融合 stream 上和 GEMM 串行的传输 kernel（发包、local copy、layout、final 等，包括它们等其他 rank 的时间）：
     0.51 / 1.13 ms；
  2. 融合的 GEMM 段比串行里的 GEMM 段慢：0.43 / 1.06 ms。融合的 GEMM 段和纯 GEMM 基本一样快（uniform / router 层合计差 1–3%），
     慢在串行沾了功耗的光：整卡顶在 2.5 kW 功耗墙上，串行的搬运阶段 CU 空闲、功耗低，随后的 GEMM 段比纯 GEMM
     快约 12%；融合的 GEMM 全程和搬运并发，拿不到这份余量。这一项改调度消除不了（§4.4）。

## 1. 资源分工

### 1.1 谁做什么

| 执行者 | 做的事 | kernel / 包 |
| --- | --- | --- |
| CU（一条 stream） | 路由、写 SDMA 包、本 rank 自己的行、layout、grouped GEMM、join、final、release | `dispatch_kernel`（route + placed post）、`replay_kernel`、`local_copy_kernel`、`layout_kernel`、FlyDSL grouped GEMM、`join_kernel`、`placed_pgrad_kernel`、`placed_combine_kernel`（combine 的 post）、`placed_combine_final_kernel`、`release_kernel` |
| SDMA 引擎（每 rank 16 个队列，队列 i 在引擎 i % 16） | 跨卡搬所有行；按内存字放行 | `COPY_LINEAR`（行）、`FENCE`（写 chunk 字 / combine 字）、`POLL_REGMEM`（等 m-block 计数器）、`ATOMIC`（到达字） |
| host | 只在 forward 的 `placed_recv` 里读一次接收行数（分配 `h`、定 GEMM 的 grid），不 sync stream | — |

发包 kernel 每个队列一个 block，把这次传输的全部包写进 16 个 ring 后敲 doorbell 就结束；之后引擎在后台搬，CU
接着跑 stream 上后面的 kernel。跨卡的行一律由引擎搬（Zero 的原则）。本 rank 发给自己的行是例外：引擎的本卡拷贝
整卡只有约 1.0–1.1 TB/s（push 到 3 个 peer 约 1.41 TB/s），门控 GEMM 等的传输会被它卡住，所以 placed dispatch 和
带 `cu_local` 的 replay 由 `local_copy_kernel` 在 CU 上拷，本 rank 的 chunk 字照常由各队列写（前面没有行）。

### 1.2 同步用的内存字

| 字 | 谁写 | 谁等 | 含义 |
| --- | --- | --- | --- |
| chunk 字 `(源 s, chunk c, 队列 i)`，在接收端 staging 的信号页 | 源 s 的队列 i 发完 (本接收端, chunk c) 的行后，`FENCE` 写 staging 的代际 | 门控 GEMM：m-block 的线程 `s·Q + i` 各等一个字（system scope 读，`s_sleep` 退避），然后 barrier | chunk c 的行全部落地 |
| 到达字 `(源 s, 队列 i)` | 每个队列最后 `ATOMIC` 加一 | `join_kernel` | 这次传输的所有行和 metadata 落地 |
| m-block 计数器 `counters[j]` | GEMM 每写完 m-block j 的一个 n-block：system scope 的 store 全部退休后，thread 0 system scope 加一 | 引擎 `POLL_REGMEM(counters[j] ≥ ⌈H / 256⌉)`（H = 7168 时是 28） | m-block j 的 y 写完，可以搬 |
| combine 字 `(源 r, 队列 i)` | combine 每个队列最后给每个 rank `FENCE` 写 seq | `placed_combine_final_kernel` | 这个队列的 POLL 和拷贝都结束了 |
| staging 释放字 | `release_kernel` 写这次的代际 | 下一次用同一块 staging 的发包（`wait_staging_free`） | 所有 rank 都用完了上一代 staging |

所有字都带代际（staging 的 gen、combine 的 seq），`FENCE` 写值而不是累加，所以同一块 buffer 被融合和非融合的调用
交替使用时期望值仍然确定。另外还有 routing buffer 的释放字，以及 combine c 复用 c − 2 的槽位 buffer 时等的 done 字。

### 1.3 一层里的五段传输

| 段 | 方向 | 传输 | GEMM | 重叠方式 |
| --- | --- | --- | --- | --- |
| A | fwd | placed dispatch：x 的行（8 个 chunk） | fc1 `h = x @ w1ᵀ` | 门控（§2.1） |
| B | fwd | placed combine：y 的行回到源 rank 的 (token, k) 槽位 | fc2 `y = a @ w2ᵀ` | 计数放行（§2.2） |
| C | bwd | placed replay：dY 的行（8 个 chunk） | fc2 dgrad `dY @ w2`（NN），join 之后 dW2 读 staging | 门控 |
| D | bwd | placed combine（带 `grad_permuted_probs`）：dx、dprobs | fc1 dgrad `dh @ w1`（NN） | 计数放行 |
| E | bwd | placed replay：x 的行（1 个 chunk，全走引擎） | D 的 dgrad 和 dW1 `dhᵀ @ X_perm` | replay 和 D 并发，dW1 在 join 之后读 staging（§2.3） |

一个 pool 只有两块 staging buffer（每块 capacity 行，默认是每 rank 平均行数 T·K 的 1.5 倍），每个 dispatch / replay 从发包起占一块，
到 join（或 `release_staging`）为止。

## 2. 两种重叠方式

### 2.1 门控 GEMM：先搬后算（A、C）

```
stream : dispatch | local copy | layout | 门控 GEMM：chunk 0 的 m-block … chunk 7 的 m-block | join | release
SDMA   :          |== chunk 0 ==|== chunk 1 ==| … |== chunk 7 ==|
```

1. **发包**（`dispatch_kernel`：先 route，给每个 (token, expert) 认领位置并发布 count matrix；再 placed post）。
   接收端的本地 expert 按行数分成 C = 8 个 chunk，所有 rank 用同一个 count matrix 算出相同的边界。每个队列按 chunk
   顺序发：对 c = 0 … 7，队列 i 从接收端 `me + i` 起轮流走各 rank，发 chunk c 里每个 expert e 的第 `(i + e) % Q`
   片行，每发完一个 (接收端, chunk) 就 `FENCE` 一次 chunk 字。每个 (token, k) 一行，直接写到接收端 staging 里
   expert 连续布局的最终位置：staging 本身就是 GEMM 的 A，没有空洞，也没有 copy-out。
2. **local copy**：本 rank 自己的行由 CU 拷进 staging（§1.1）。
3. **layout**（1 个 block，只读 count matrix）：`group_lens` / `group_offs`、combine 要用的元数据、按行序排的
   m-block 表（每项是 expert、首行、行数、chunk）。随后 host 读接收行数，这是整层唯一的 host 等待，不 sync stream。
   C 段的 replay 复用 dispatch 的 layout，没有这一步。
4. **门控 GEMM**（FlyDSL，一个 workgroup 算一个 256 × 256 块）：m-block 按行序也就是 chunk 序发射；开始加载前，
   线程 `s·Q + i` 等字 `(s, chunk, i)` 达到这次的代际，然后 barrier。A 按 m-block 的行范围读，不读段外的行：段外的
   行可能还没落地，读了会在 cache 里留下旧数据。
5. **join**：等所有到达字，写 `permuted_probs` 和 combine 要用的逆映射 `row → (源 rank, token, k)`；之后
   `release_kernel` 归还 staging（C 段在 dW2 读完 staging 之后才归还）。

代价都在 stream 上：门控 GEMM 前的发包、local copy、layout 必须串行；首个 chunk 落地前 GEMM 只能等；每个 chunk
的 `FENCE` 会排空队列的拷贝流水（每个约 7–10 µs）。

### 2.2 计数放行：先算后搬（B、D）

```
stream : combine post（清计数器、写包） | 计数 GEMM：写 y，每个 n-block 给 m-block 计数器加一 | final：等字，Σ_k 槽位
SDMA   :         POLL m-block 0 |== m-block 0 的行 ==|== m-block 1 ==| … |== 尾 ==|
```

1. **combine post**（`placed_combine_kernel`，GEMM 之前，每个队列一个 block）：先等所有 rank 做完 combine c − 2
   （它的槽位 buffer 要被复用），把本次各 m-block 的计数器清零；m-block j 归队列 `j % Q`，每个含其他 rank 行的
   m-block 写一个 `POLL_REGMEM(counters[j] ≥ 28)`，后面每行一个 `COPY_LINEAR` 到源 rank 的槽位 `t·K + k`；最后给每个
   rank 写 combine 字。D 段先由 `placed_pgrad_kernel` 把 `grad_permuted_probs` 按源 rank 散开，combine post 在 POLL 之前给每个源 rank
成段发回。
2. **计数 GEMM**：y 用 system scope、non-temporal 的 store 写；一个 256 × 256 块的 store 全部退休后 thread 0 给它的
   m-block 计数器加一。计数到 28 时引擎越过 POLL，开始搬这个 m-block 的行，GEMM 继续算后面的块。
3. **final**（`placed_combine_final_kernel`）：等所有 (rank, 队列) 的 combine 字，对每个 token 按 k 的固定顺序用 fp32
   把 K 个槽位相加（结果逐位可复现）；本 rank 自己的 entry 直接从 y 读，引擎从不拷它们。

GEMM 不等任何数据，所以不会被搬运卡住；暴露的是尾巴：最后几个 m-block 写完后才开始搬，final 要等它们落地，再加上
求和本身。

### 2.3 x 的 replay（E）

forward 只保存 x，不保存 `[rows, H]` 的 X_perm。dispatch 的 backward 先发 x 的 placed replay（1 个 chunk，
`cu_local=False`：dW1 之前没人等它，全部交给引擎，不占 stream），然后是 D 的 combine post 和计数 dgrad；x 的行在
dgrad 运行期间落地，join 之后 dW1（variable-K grouped GEMM）直接读 staging，读完归还；最后是 dx 的 final 和 routing
buffer 的释放。

x 的 replay 要占一块 staging，它的发包先等所有 rank 归还这块 staging 的上一代（`wait_staging_free`），这是 rank 之间
的耦合点（§3.4）。

## 3. 在 stream 上怎样执行

### 3.1 规则

- 一个 pool 的所有调用在同一条 stream 上，所有 rank 同序；没有第二条 stream，没有 event 等待。
- 唯一的 host 等待是 forward `placed_recv` 读接收行数：dispatch kernel 拿到所有 rank 的计数后写进 host 内存，host 等的
  是这个值，GPU 继续执行之前排进去的工作。
- CU 上的等待（门控 GEMM 等 chunk 字、发包等 staging 释放、final 等 combine 字）都用 `s_sleep` 退避，不和同一 CU 上的
  GEMM 抢发射周期。
- 传输在 join 之前一直持有源 tensor（x / dY），期间不能改写。

### 3.2 forward

op 的 forward 在 stream 上的 kernel 顺序（T = 8192，uniform，rank 0 的实测时长随旧机器的 trace 丢失，待在新机器上
重抓）：

| # | kernel | 引擎同时在做 |
| --- | --- | --- |
| 1 | `dispatch_kernel`（route + placed post） | 开始搬 chunk 0 |
| 2 | `local_copy_kernel`（本 rank 自己的行） | chunk 0、1 … |
| 3 | `layout_kernel`，随后 host 读接收行数 | |
| 4 | fc1 门控 GEMM | 按 chunk 搬，GEMM 跟在后面 |
| 5 | `join_kernel`、`release_kernel`（staging） | |
| 6 | SwiGLU × probs（`swiglu_with_probs`） | |
| 7 | `placed_combine_kernel`（combine post） | 停在 m-block 0 的 POLL 上 |
| 8 | fc2 计数 GEMM | y 的行跟着 m-block 搬 |
| 9 | `placed_combine_final_kernel` | 尾巴 |

### 3.3 backward

同上，时长待重抓：

| # | kernel | 引擎同时在做 |
| --- | --- | --- |
| 1 | `replay_kernel`（dY，8 个 chunk）、`local_copy_kernel` | 开始搬 dY 的 chunk 0 |
| 2 | fc2 dgrad 门控 GEMM（NN） | 按 chunk 搬，GEMM 跟在后面 |
| 3 | `join_kernel`、dW2 wgrad（读 dY 的 staging）、`release_kernel`（staging） | |
| 4 | SwiGLU 的 backward | |
| 5 | `replay_kernel`（x，1 个 chunk，全走引擎；发包先等 staging 被所有 rank 归还） | 开始搬 x 的行 |
| 6 | `placed_pgrad_kernel`、`placed_combine_kernel`（dx，带 prob 梯度） | x 的行（dx 的 POLL 和行排在它们后面） |
| 7 | fc1 dgrad 计数 GEMM（NN） | x 的行搬完后，dx 的行跟着 m-block 搬 |
| 8 | `join_kernel`（x）、dW1 wgrad（读 x 的 staging）、`release_kernel`（staging） | dx 的尾巴 |
| 9 | `placed_combine_final_kernel`（dx、dprobs）、`release_kernel`（routing） | |

### 3.4 跨 rank 的耦合

各 rank 的 GEMM 快慢不同（同一 shape 下 rank 间差 7–13%；hot 路由下各 rank 的行数也不同），但传输把它们绑在一起：
发包要等所有 rank 归还同一块 staging 的上一代，join 和 final 要等最慢的 rank 发出的行。op 里 x replay 用的那块
staging 上一代是 dY 的 replay，它在 dW2 之后才归还，所以 x replay 要等所有 rank 做完 dW2（§5 的 staging FIFO 针对
的就是这个假依赖）。

E 段连续迭代（`--trace-loop`，T = 8192，uniform）时，快的 rank 0 每次在 replay 的发包里等 422–484 µs，慢的 rank 1
只要 48 µs；rank 1 的 fc1 dgrad 2159–2176 µs、dW1 1923–1927 µs，比 rank 0 的 1916–1965 µs、1705–1754 µs 长 10–13%。
两者的迭代周期相同（约 4.25–4.30 ms）：整组按最慢的 rank 的节奏走。

## 4. 重叠率

### 4.1 怎样测

`overlap_rate.py`（§6）对每一段用四种方式运行，所有 GEMM 都用同一个 kernel，数据也在同一组 buffer 上：

| 方式 | 内容 |
| --- | --- |
| fused | 算子实际的执行方式：传输和门控 / 计数 GEMM 同时进行 |
| serial | 同一个传输先做完（dispatch / replay 先 join，combine 在 y 写完后才发包），再跑不门控的同一个 GEMM |
| xfer | 只有传输：它在 stream 上的所有 kernel（发包、local copy、layout、join / final）加上引擎搬运，没有 GEMM |
| gemm | 只有 GEMM |

每条路径持续运行 2.5 s（原因见下），时间是整段循环的墙钟时间除以迭代次数。fused 和 serial 在循环里还在每个
"传输 kernel / GEMM"的边界上 record 一个 event。event 首尾相接覆盖整个循环，所以每种方式的时间 = 传输段 +
GEMM 段（两段之和与墙钟时间相差不到 1 µs）。各段取 4 个 rank 的平均：

- serial 的传输段：发包、local copy、layout、join / final、release，以及这些 kernel 等引擎、等其他 rank 的时间；
  serial 的 GEMM 段：不门控的 GEMM（E 段还有 dW1 wgrad）。
- fused 的传输段：stream 上和 GEMM 串行的传输 kernel 及其间的空隙；fused 的 GEMM 段：门控 / 计数 GEMM（E 段
  还有 dW1 wgrad），包括门控 GEMM 内部等 chunk 的时间。

重叠率和暴露：

- **重叠率** = `(serial − fused) / serial 的传输段`：重叠相比"先搬后算"省下了多少搬运时间；
- **暴露** = `serial 的传输段 − (serial − fused)` = `fused − serial 的 GEMM 段`
  = `fused 的传输段 + (fused 的 GEMM 段 − serial 的 GEMM 段)`：搬运里没有藏住、仍在关键路径上的时间。

serial = 传输段 + GEMM 段，所以重叠率的上限就是 100%，对应融合做到和串行里的 GEMM 段一样快。xfer 和 gemm 两种
方式只作参考（gemm 各 rank 独立运行，取的是 rank 0 的时间）。

**串行里的传输段比单独搬运长**：T = 8192 uniform 一层 4395 vs 4081 µs（+8%），hot 路由 5887 vs 4686 µs（+26%）。
串行时各 rank 的 GEMM 快慢不同（rank 间差 7–13%，§3.4；hot 路由下各 rank 的行数也不同），快的 rank 在传输段里
等慢的 rank：发包要等所有 rank 归还上一代 staging，join 要等慢 rank 发出的行。这是串行执行本来就有的代价，所以
算在传输段里。表里同时列出用传输段最长 / 最短的 rank 算出的重叠率范围。

D 段（dgrad 后立即做 final）只作为机制参考。E 段按 op 的顺序运行，已经包含 D 的 combine，所以层的合计是
A + B + C + E，传输段包括 E 里 x replay 和 dx combine 两个传输。

**为什么要持续运行**：MI455X 在这些负载下顶在约 2.5 kW 的功耗墙上（空闲约 0.85 kW），GFX 时钟随负载变化很大。
下表是 T = 8192、uniform 时每种方式持续运行 2.5 s，用 `amd-smi` 采样得到的最热那张卡的功耗和 4 卡平均 GFX
时钟（最高 2.4 GHz）：

| 段 | fused | serial | xfer | gemm |
| --- | --- | --- | --- | --- |
| A | 2502 W / 1354 MHz | 2458 W / 1691 MHz | 1477 W / 2227 MHz | 2513 W / 1273 MHz |
| C | 2490 W / 1355 MHz | 2454 W / 1868 MHz | 1487 W / 2238 MHz | 2513 W / 1222 MHz |
| E | 2512 W / 1356 MHz | 2468 W / 1610 MHz | 1626 W / 2231 MHz | 2446 W / 1363 MHz |

所有带 GEMM 的方式都在功耗墙上，纯 GEMM 循环的时钟最低。串行方式中有 CU 空闲、只有引擎在搬的阶段，功耗低，
随后的 GEMM 段能跑在更高的时钟上。event 直接量到了这一点：T = 8192 uniform 一层，串行里的 GEMM 段是 6986 µs，
比纯 GEMM 循环（7967 µs）快 12%；融合的 GEMM 段是 8045 µs，只比纯 GEMM 慢 1%。

所以如果用"短窗口轮流跑"（每条路径 20 次迭代，然后换下一条）计时，各路径的时钟状态会互相串扰：纯 GEMM 在持续
运行时会慢 10–22%（T = 8192 时 A 的 GEMM 从 1645 µs 变成 2008 µs，E 从 3504 µs 变成 3846 µs），串行和融合也各自
偏移。因此下面的数字都是每条路径持续运行 2.5 s 测得的。

融合结果和不门控 GEMM / 普通 combine 的结果逐位一致（9 个 shape 都检查过）：重叠不改变数值。

### 4.2 整层（A + B + C + E，持续运行，µs）

| T，路由 | 串行 | 传输段 | GEMM 段 | 融合 | 传输段 | GEMM 段 | 重叠率 | rank 范围 | 暴露 | fwd / bwd 重叠率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048，uniform | 4109 | 1698 | 2411 | 3344 | 506 | 2838 | **45%** | 43–47% | 933 | 44% / 46% |
| 2048，router | 3823 | 1513 | 2310 | 3127 | 452 | 2675 | **46%** | 44–48% | 817 | 44% / 47% |
| 2048，hot | 4156 | 1847 | 2309 | 3285 | 659 | 2626 | **47%** | 44–51% | 976 | 51% / 44% |
| 4096，uniform | 6447 | 2489 | 3958 | 5333 | 727 | 4606 | **45%** | 43–47% | 1375 | 42% / 47% |
| 4096，router | 5879 | 2285 | 3594 | 4771 | 603 | 4168 | **49%** | 46–51% | 1177 | 47% / 50% |
| 4096，hot | 6924 | 3085 | 3839 | 5465 | 1150 | 4315 | **47%** | 44–53% | 1626 | 49% / 46% |
| 8192，uniform | 11381 | 4395 | 6986 | 9170 | 1125 | 8045 | **50%** | 49–52% | 2184 | 49% / 51% |
| 8192，router | 10409 | 4115 | 6294 | 8260 | 1006 | 7254 | **52%** | 50–55% | 1966 | 49% / 55% |
| 8192，hot | 12657 | 5887 | 6769 | 9899 | 2170 | 7729 | **47%** | 43–53% | 3129 | 48% / 46% |

每层的暴露：T = 2048 为 0.82–0.98 ms，T = 4096 为 1.18–1.63 ms，T = 8192 为 1.97–3.13 ms。hot 路由的暴露最大：
rank 间负载不均，融合的传输 kernel 里也有等慢 rank 的时间。层合计只包含与传输有关的段，不含 SwiGLU 和 dW2。

### 4.3 分段重叠率

| T，路由 | A：dispatch → fc1 | B：fc2 → combine | C：dY → fc2 dgrad | D（参考）：fc1 dgrad → dx | E：dispatch 的 backward |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048，uniform | 43% | 45% | 44% | 30% | 48% |
| 2048，router | 46% | 41% | 49% | 28% | 47% |
| 2048，hot | 51% | 51% | 46% | 29% | 43% |
| 4096，uniform | 38% | 46% | 53% | 39% | 44% |
| 4096，router | 45% | 49% | 53% | 37% | 48% |
| 4096，hot | 45% | 53% | 54% | 34% | 43% |
| 8192，uniform | 49% | 50% | 60% | 40% | 46% |
| 8192，router | 48% | 51% | 64% | 42% | 49% |
| 8192，hot | 42% | 54% | 54% | 37% | 43% |

两个代表 shape 的绝对时间（µs，融合 = 传输段 + GEMM 段，串行 = 传输段 + GEMM 段）：

| 段 | T = 2048，uniform：融合 | 串行 | T = 8192，uniform：融合 | 串行 |
| --- | --- | --- | --- | --- |
| A | 814 = 148 + 667 | 1013 = 464 + 549 | 2256 = 291 + 1964 | 2790 = 1094 + 1696 |
| B | 476 = 123 + 353 | 609 = 294 + 315 | 1386 = 273 + 1113 | 1809 = 854 + 954 |
| C | 517 = 70 + 447 | 688 = 390 + 299 | 1239 = 155 + 1084 | 1800 = 941 + 859 |
| D | 795 = 147 + 648 | 883 = 293 + 590 | 2320 = 294 + 2026 | 2652 = 837 + 1814 |
| E | 1537 = 165 + 1372 | 1799 = 550 + 1248 | 4290 = 406 + 3884 | 4981 = 1505 + 3476 |

### 4.4 暴露去了哪里

暴露 = 融合的传输段 + (融合的 GEMM 段 − 串行的 GEMM 段)，两项都来自同一次持续运行的 event。第二项再拿纯 GEMM
（gemm 方式）分成两部分：融合的 GEMM 比纯 GEMM 慢的（门控等数据、并发搬运的争用），和纯 GEMM 比串行的 GEMM
段慢的（串行的功耗平均）。最后一列是隔离 trace（§6）里这些传输 kernel 的明细，只说明构成，绝对值比持续运行时小。

| 段 | 暴露 | 融合的传输段 | 融合 GEMM − 串行 GEMM | 其中：融合 GEMM − 纯 GEMM | 纯 GEMM − 串行 GEMM | 主要传输 kernel（隔离 trace） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **T = 2048，uniform** | | | | | | |
| A | 266 | 148 | 118 | −22 | 140 | 发包 46，local copy 19，layout 12，release 10，join 6 |
| B | 160 | 123 | 37 | −11 | 49 | final 87（求和约 33），发包 11 |
| C | 218 | 70 | 148 | **90** | 58 | 发包 26，local copy 18，release 5 |
| D（参考） | 205 | 147 | 58 | −33 | 91 | final 81，发包 10 |
| E | 288 | 165 | 124 | 18 | 106 | final 33，x 发包 21，combine 发包 11 |
| 层（A+B+C+E） | **933** | **506** | **427** | **74** | **353** | |
| **T = 8192，uniform** | | | | | | |
| A | 559 | 291 | 268 | −55 | 323 | 发包 70，local copy 59，layout 14，join 11，release 11 |
| B | 431 | 273 | 158 | 7 | 152 | final 189（求和约 90），发包 15 |
| C | 380 | 155 | 224 | 81 | 144 | local copy 50，发包 37，release 5 |
| D（参考） | 505 | 294 | 212 | 4 | 208 | final 154，发包 14 |
| E | 813 | 406 | 408 | 46 | 362 | final 90（全是求和），x 发包 40，combine 发包 17 |
| 层（A+B+C+E） | **2184** | **1125** | **1059** | **78** | **981** | |

结论：

1. **stream 上几乎没有空等**（隔离 trace 里 kernel 之间的空隙 3–21 µs）。搬运从不让 stream 停下来，它只会通过
   stream 上的传输 kernel、门控 GEMM 内部等数据和 GEMM 变慢显现。
2. **融合 stream 上的传输段占暴露的一半左右**（uniform / router 51–55%，hot 68–71%）。门控 GEMM 前的发包和
   local copy 必须串行执行：GEMM 要等本 rank 的行拷完才能开始。B 和 D 的 final 包含求和（33–90 µs，任何实现都要
   做的归约）和等尾巴（最后几个 m-block 写完后才开始搬）。持续运行时这些 kernel 比隔离 trace 里长（uniform 一层
   T = 2048 为 506 vs 384 µs，T = 8192 为 1125 vs 656 µs），多出来的是等其他 rank：发包等上一代 staging 被所有 rank
   归还，final 等慢 rank 的行。hot 路由下这部分最大。
3. **融合的 GEMM 段和纯 GEMM 基本一样快**（uniform / router 层合计差 1–3%），只有 C 多 81–90 µs：门控 GEMM 要等 dY 的首个 chunk
   和 chunk 之间的数据。T = 2048 时 dY 的单独搬运（382 µs）比 fc2 dgrad（357 µs）还长。
4. **第二项的大头是串行里的 GEMM 段比纯 GEMM 快**：T = 8192 uniform 一层 981 µs（12%）。串行有一段低功耗的
   搬运阶段，GEMM 段在功耗墙下拿到更高的时钟；融合的 GEMM 全程和搬运并发，拿不到。这一项改调度消除不了，只能靠
   少搬字节。

## 5. 可改进点

按对 T = 8192 层时间的预期收益排序，均未实现；量级是根据 §4.4 的分解做的估计，没有实测：

| 方向 | 针对 | 估计量级 | 说明 |
| --- | --- | --- | --- |
| x replay 改为保存 forward 的 staging | E 的搬运和 GEMM 变长 | 每层 0.2–0.4 ms | 用显存换搬运：每层每个 micro-batch 多占 `rows × H × 2 B`（T = 8192 约 0.95 GB），省掉约 0.6 ms 的 x 搬运和它带来的 GEMM 变长。设计稿 D4 当时为了省显存选了 replay |
| 门控 GEMM 前的串行段 | A、C | 每段 30–100 µs | GEMM 不等 host 的行数（grid 按 capacity 上界发射，`live` 掩码已经有了），去掉约 24 µs 的 host 空隙；local copy 并进发包 kernel 或者和 layout 并行；本 rank 的 m-block 等一个"本卡 chunk 字"，不让整个 GEMM 等 local copy |
| staging 改为 FIFO 复用 | bwd，hot 路由 | 非热点 rank 0.15–0.54 ms | 去掉 x replay 对所有 rank 的 dW2 的假依赖（§3.4） |
| combine 的尾巴 | B、D | 35–100 µs | final 按 token 就绪逐步求和；或者调用方利用拆开的 post / final 接口，在中间插入其他 CU 工作（例如 shared expert） |
| C 的首个 chunk | C，小 T | ≤ 100 µs | 首个 chunk 切得更小，或者让本 rank 行多的 m-block 先算 |

## 6. 复现

测量脚本在 `agent/workspace/zero_ep_grouped_gemm_flydsl_gfx1250_20261229/scripts/`（不在仓库里）。4 卡、
`HSA_ENABLE_SDMA=0`：

```bash
# 持续运行 2.5 s/路径（§4.2、§4.3）；同时在 host 上采样功耗和时钟
python3 scripts/clock_sampler.py overlap/clock_sustained_ev.txt &
for T in 2048 4096 8192; do
  torchrun --nproc-per-node 4 scripts/overlap_rate.py --T $T --repeats 1 --iters 10 --warmup 3 \
      --clock-secs 2.5 --clock-paths all --clock-csv overlap/sustained_ev.csv | tee -a overlap/sustained_ev.log
done
kill %1
python3 scripts/sustained_agg.py overlap/sustained_ev.csv overlap/sustained_ev.log overlap/clock_sustained_ev.txt

# 隔离 trace：传输 kernel 的明细（§4.4 最后一列）；--trace-loop 改为连续迭代（§3.4）
torchrun --nproc-per-node 4 scripts/overlap_rate.py --T 8192 --routings uniform --repeats 3 \
    --trace profiles/overlap_all --trace-paths all
python3 scripts/overlap_decomp.py profiles/overlap_all 8192 uniform

# op 的 forward / backward 时间线（§3.2、§3.3），trace 来自 trace_cmp.py
python3 scripts/phase_timeline.py profiles/cmp_r20 T8192_E256_uniform --path zepF --phase fwd --ranks 0
```

数据：`overlap/sustained_ev.csv`（每段 fused / serial 的传输段、GEMM 段，`*_xfer_min` / `*_xfer_max` 是各 rank
的范围）、`overlap/sustained_ev_summary.csv`（`hidden` 列即重叠率）、`overlap/clock_sustained_ev.txt`。上一轮不带
event 的持续运行（`overlap/sustained*.csv`）和短窗口轮流跑的结果（`overlap/overlap_run{1,2,3}.csv`，受时钟串扰）
保留，仅供对照。
