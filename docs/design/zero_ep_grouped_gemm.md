# ZeroEP grouped GEMM：dispatch + grouped GEMM 与 grouped GEMM + combine 设计

状态：设计稿，待 review。分支 `feat/zero-ep-grouped-gemm`（基于 `origin/main` 379c63fb）。

两个融合算子，对标 MegaMoE 的 `dispatch_grouped_gemm` / `grouped_gemm_combine`，但跨 rank 的数据**只由
SDMA copy engine 搬**（Zero 的原则），CU 只做 GEMM 和最后的求和：

- `zero_ep_dispatch_grouped_gemm`：`h[p] = x[token(p)] @ w1[e(p)]^T`，行一落地对应的 GEMM tile 就开算。
- `zero_ep_grouped_gemm_combine`：`out[t] = Σ_k y[p(t,k)]`，`y = a @ w2[e]^T`；tile 一写完，引擎就把它的行搬回源 rank。

## 0. 背景与目标

### 现状

ZeroEP（`csrc/kernels/zero/ep/`）的 dispatch / combine 和 expert GEMM 是分开的三段：

1. **dispatch**：每个 (token, 其他 rank) 一次 SDMA `COPY_LINEAR`，写到接收端 staging buffer 中"该 token 在本 rank
   第一个 entry"的位置（同 token 的其他 entry 不发，staging 里留空洞）。接收端的 `wait` 在 CU 上把每行拷到
   token 的所有 entry（expand），本 rank 发给自己的行由 local copy 从 `x` 拷，得到 expert 连续的 `recv_x`。
2. **GEMM**：Turbo grouped GEMM 读 `recv_x`。
3. **combine**：reduce block 在 CU 上按 (源 rank, token) 把本地 expert 的输出求和成 partial 行，post block
   用 SDMA 成段发回，源端 `combine_final` 再把各 rank 的 partial 相加。

`docs/features/zero.md` 的实测（4× MI455X，EP4，hidden 7168，256 experts，top-8，uniform）：

| tokens/rank | GEMM alone | ZeroEP + GEMM | 多出来的 | combine（round trip − dispatch） |
| ---: | ---: | ---: | ---: | ---: |
| 1024 | 740 | 785 | +45 | ~75 |
| 2048 | 1196 | 1274 | +78 | ~105 |
| 4096 | 1835 | 2065 | +230 | ~160 |
| 8192 | 3270 | 3502 | +232 | ~290 |

4096 tokens 以上多出来的基本就是 `wait` 的 CU copy-out（接近 HBM 带宽，不和 GEMM 重叠）；combine 的 reduce 和
final 也都在 GEMM 之后串行执行。

### 目标

1. 两个融合算子（forward + backward，autograd），数据面全部走 SDMA，GEMM 前没有 copy-out，GEMM 后没有 CU reduce。
2. 和 ZeroEP 共用 `ZeroEPPool`（staging / routing buffer、队列、epoch），可与非融合的 ZeroEP 调用在同一个 pool 上混用。
3. 性能：dispatch + GEMM 相对 "GEMM alone" 的额外开销压到今天的 1/3 以下（4096 / 8192 tokens）；GEMM + combine
   比 "GEMM + ZeroEP combine" 快；两者在所有测点都不慢于非融合路径。具体数字 M0 实测后校准（见 §9）。

### 非目标（第一期）

gfx950；FP8 / MXFP8；跨节点；CUDA graph capture（和 ZeroEP 一样，host 要等 `received_rows` 来确定输出行数）；
`hidden * 2` 不是 256 字节倍数的形状（见 §6）。

## 1. 决定设计的事实

### 1.1 SDMA 带宽（`zero/docs/collectives/DESIGN.md` §0，4× MI455X）

| 路径 | 速率 |
| --- | --- |
| SDMA push（本卡读，写 3 个 peer） | ~1.41 TB/s 出，每条链路 ~470 GB/s |
| SDMA 写本卡（本卡拷贝、pull） | 合计 ~1.0–1.1 TB/s，整卡共享上限 |
| push 与本卡拷贝并发 | 互相挤占（push 3×64 MiB + 本卡 64 MiB：185.9 µs，push 单独 144.7 µs） |
| 一次 post + join | ~10–15 µs |

### 1.2 每行的 GEMM 时间和搬运时间

DeepSeek-V3 形状：hidden H = 7168（一行 14 336 B），FFN F = 2048。按 2.5 PFLOPS 估算 GEMM：

| | 每行 FLOPs | GEMM 每行 | SDMA 每行（push ~10 ns，本卡 ~14 ns） | GEMM / 搬运 |
| --- | ---: | ---: | ---: | ---: |
| fc1（N = 2F = 4096，K = H） | 58.7 M | ~23.5 ns | ~11 ns | ~2.1× |
| fc2（N = H，K = F） | 29.4 M | ~11.7 ns | ~11 ns | ~1.0× |

dispatch 的搬运能完全藏在 fc1 后面；combine 的搬运和 fc2 的 GEMM 时间大致相当，是本设计的主要风险（§10）。

### 1.3 ZeroEP 当前协议不能直接给 GEMM 逐步放行

- 发送端 queue i 拿每个 expert 行的第 `(i + e) % Q` 片，到达信号按 (源 rank, 队列) 计（`ep/gfx1250/post.cuh`）。
  每个 expert 都散在全部 16 个队列上，任何一个 GEMM tile 要等几乎全部队列到齐，也就是整个 dispatch 结束。
- staging 里只有"第一个 entry"的行，同 token 的其他 entry 是空洞，GEMM 不能直接按连续行读。

### 1.4 GEMM tile 的能力

| | HIP Zero GEMM tile（`csrc/kernels/zero/gemm`） | FlyDSL Mega tile（`mega/gfx1250/bf16/gemm_nt_tile.py`） |
| --- | --- | --- |
| B 布局 | 只有 NT | NT 和 NN（`ds_load_tr16_b128`，不用转置权重） |
| A gather | 无。HipKittens 没有 TDM gather 封装；Mega 实测 gfx1250 的 TDM gather 约每 500 次 launch 悄悄写坏一次相邻 workgroup 的 LDS | 有（`global_load_async_to_lds_b128`） |
| 分组 / 尾行掩码 | 没有（M 要是 256 的倍数），要加 | 有：`tile_to_expert` 表、`m_rows`、`live` 掩码空 tile |
| 等 flag / 写完计数 | collective GEMM 有现成的 schedule / epilogue | Mega dispatch_gemm / gemm_combine 有现成写法 |
| 和 Zero SDMA 协议配合 | Zero collective GEMM（HIP 后端） | Zero collective GEMM 的 FlyDSL 后端（`fused_collective_gemm/gfx1250/zero_collective_gemm.py`） |

训练的反向需要 NN（dgrad：`da = dy @ w2`，`dx = dh @ w1`）；每步把全部 expert 权重（EP4 每层约 5.6 GB）转置
一次不可接受。

### 1.5 M0 实测（4× MI455X，EP4，E = 256，K = 8，H = 7168，F = 2048，uniform 路由）

**单卡 GEMM**（每个 expert 恰好 T·K/64 行，256 的倍数）：Mega tile fc1 2.3–2.6 PFLOPS、fc2 2.1–2.2 PFLOPS，
Turbo grouped GEMM 1.3–1.65 PFLOPS；NN 与 NT 同档。D2 确认。

**4 卡、真实路由**（`scripts/zep_ggemm/m0_placed_bench.py`：串行逐步，各路径在每轮里轮流跑以抵消时钟漂移，
7 轮中位数，取各 rank 最大值；单位 µs）。随机路由下每个 expert 的行数不是 256 的倍数，T = 2048 时平均每 expert
257 行、101 个 m-block（理想 64.3），所以 GEMM 只有 1.2–1.7 PFLOPS，两个 GEMM 后端吃同样的尾部。

| T（每 rank 收到的行） | 2048（16 464） | 4096（33 042） | 8192（65 612） |
| --- | ---: | ---: | ---: |
| ZeroEP dispatch + wait | 132 | 209 | 363 |
| placed dispatch + join，C = 1 / 2 / 4 / 8 | 235 / 270 / 321 / 444 | 385 / 421 / 497 / 612 | 673 / 718 / 806 / 981 |
| fc1 tile alone | 774 | 1207 | 2278 |
| ZeroEP d + w + tile | 861 | 1415 | 2537 |
| ZeroEP d + w + Turbo grouped GEMM | 1312 | 2070 | 3564 |
| **融合 dispatch + tile**，C = 1 / 2 / 4 / 8 | 950 / 882 / 848 / **847** | 1473 / 1365 / 1303 / **1264** | 2627 / 2410 / 2593 / **2218** |
| ZeroEP combine | 113 | 169 | 278 |
| placed combine | 296 | 485 | 802 |
| fc2 tile alone | 584 | 792 | 1336 |
| tile + ZeroEP combine | 701 | 972 | 1538 |
| Turbo grouped GEMM + ZeroEP combine | 720 | 1178 | 2166 |
| **融合 tile + combine** | **648** | **864** | **1333** |

结论：

- placed 搬运本身比 ZeroEP 慢：dispatch 1.8–1.9×、combine 2.6–2.9×，与 D1 多出的字节（EP4 约 2.2×）相符。
- 每个 chunk FENCE 会排空队列的拷贝流水，约 7–10 µs 一个（C = 8 比 C = 1 多 28 个 / 队列，多 210–310 µs）。
  但搬运藏在 GEMM 后面，chunk 越多 GEMM 越早开始，融合路径仍是 C = 8 最好，默认 C = 8。
- 融合 dispatch 相对 tile alone 的额外开销：74 / 57 / ≈0 µs，ZeroEP 串行是 88 / 209 / 259 µs。拆开看
  （T = 2048 / 8192）：SDMA 与 GEMM 抢 HBM 约 +55 / +120 µs（独立 GEMM 旁边跑 placed 搬运），首 chunk 启动与
  chunk 间等待约 20 / 60–85 µs，门控本身（数据全到时）≤ 2%。T = 2048 时 ZeroEP 还多一份好处：wait kernel 用 CU
  刚写完的 `recv_x` 还在 cache 里，GEMM 读旧 buffer 时慢 40–64 µs。
- 融合 combine 相对 tile alone 的额外开销 65 / 72 / ≈0 µs，ZeroEP 串行是 117 / 180 / 202 µs。原先担心的 combine
  侧暴露（§10 第一条）没有出现，第一期不加"去重 / 预归约"模式。
- 对现有路径（ZeroEP + Turbo grouped GEMM），一层 forward：dispatch 侧 −35% / −39% / −38%，combine 侧
  −10% / −27% / −38%；对同一个 FlyDSL tile 加 ZeroEP 串行，−2% / −11% / −13% 与 −8% / −11% / −13%。

## 2. 核心设计决策

### D1 数据放置：每个 (token, k) 一次 SDMA，直接放到最终位置（已定）

- **dispatch**：发送端给每个 (token, expert) 发一行（不再去重，本 rank 自己的行也由本卡引擎拷），直接写进接收端
  staging 里 expert 连续布局的最终位置。staging 本身就是 GEMM 的 A，稠密连续，没有空洞，没有 copy-out。
- **combine**：GEMM 写完一个 m-block，本卡引擎（被 `POLL_REGMEM` 卡住，等该 m-block 的计数器）把其中每一行直接
  写到源 rank 槽位 `slot[t][k]`；源端 final 对每个 token 把 K 个槽位相加。没有 CU reduce。

代价：线上字节比今天的去重 / 预归约多，uniform 路由下 EP4 约 2.2×（对某个 rank，平均每个 token 有 2 个 entry
落在它上面，约 90% 的 token 至少有 1 个），EP8 约 1.5×。这些字节在 GEMM 运行期间搬，dispatch 侧能完全藏住
（§1.2），combine 侧与 GEMM 大致持平。

备选（不推荐作为第一期）：

- **去重 + gather**：线上字节最少；GEMM 要按行表从 staging 和 `x` 两个 buffer gather A（只有 FlyDSL tile 能做，
  Mega 记录过 gather 路径的 VGPR MSB 问题），还要额外的行表构建；`recv_x` 不再显式存在，反向 wgrad 也得走 gather。
- **CU 预归约 combine**（复用 ZeroEP `combine_kernel` 作为 GEMM 的尾部 workgroup）：线上字节最少，但一个 token 的
  partial 要等它所有本地 expert 的 tile 都写完才能算，绝大多数 token 在 GEMM 尾部才齐，相当于 reduce 仍然串在 GEMM
  之后；Mega 在 MI455X 上也测到提前启动的 combine workgroup 拖慢 GEMM 的代价大于收益（`num_lead_combine` 默认 0）。

M0 先实测 D1 的搬运速率和对 GEMM 的干扰；如果 combine 侧暴露明显，再做"去重 / 预归约"模式作为可选项。

### D2 GEMM 后端：第一期用 FlyDSL Mega tile（已定）

SDMA 协议（post、到达字、计数器、final）全部在 C++ / HIP（`csrc/kernels/zero/ep/`）；GEMM 用新的 FlyDSL launch，
调用 `nt_gemm_tile`（稠密 A，不走 gather），两者只通过内存里的字通信。这和 Zero collective GEMM 的 FlyDSL 后端是
同一种分工。理由：NT / NN 都有（反向必需）、分组和尾行掩码现成、已在 gfx1250 MoE 形状上调过。

HIP Zero tile 作为第二后端以后再加：协议层与 GEMM 后端无关，HIP 侧要补分组 schedule、行掩码 epilogue（简单）
和 NN mainloop（工作量大）。

### D3 同步粒度

- **dispatch → GEMM**：接收端的本地 expert 按行数均分成 C 个 chunk（C 默认 8，所有 rank 由同一个 count matrix
  算出相同的边界）。发送端每个队列按 chunk 顺序发，发完 (接收端 g, chunk c) 的那一片后写一个 `FENCE`
  到 g 的到达字 `(源 s, chunk c, 队列 i) = sgen`。GEMM tile 按 chunk 顺序 launch，开算前等它覆盖的那几个源 rank
  在本 chunk 上全部队列的字 ≥ sgen。
- **GEMM → combine**：每个 m-block（expert x 的第 mb 个 256 行块）一个 32 位计数器，每个 n-block tile 写完 `+1`；
  引擎 `POLL_REGMEM` 到 `≥ n_blocks` 后搬这个 m-block 的行。与 `zero_gemm_rs` 的 stage-and-count 同一机制。
- **combine → final**：每个队列最后给每个 rank 写 `FENCE (me, 队列 i) = seq`；final 等齐所有字后求和。

### D4 反向 dW1 需要的 `X_perm`：反向重放 `x`（已定）

forward 只保存 `x`；反向在 L1 dgrad 之前发一次 placed replay（SDMA），L1 dgrad + combine 在 CU 上跑时 `x` 的行在
引擎上落地，dW1 直接读 staging。和 MegaMoE 在 gfx1250 上的做法一致，省掉每层每个 micro-batch 一份
`[rows, H]`（4096 tokens 约 470 MB）。备选：forward 的 staging 一直持有到反向（capacity 行，比精确行数多 50%）。

## 3. 接口

```python
from primus_turbo.pytorch.ops.moe.zero_ep_dispatch import ZeroEPPool
from primus_turbo.pytorch.ops.moe.zero_ep_grouped_gemm import (
    zero_ep_dispatch_grouped_gemm, zero_ep_grouped_gemm_combine)

pool = ZeroEPPool.get(group, num_experts=256, num_topk=8, hidden=7168, max_tokens=4096)

# w1 [El, 2F, H]（trans_b=True）或 [El, H, 2F]（trans_b=False），与 turbo.ops.grouped_gemm 一致
h, permuted_probs, group_lens, group_offs, handle = zero_ep_dispatch_grouped_gemm(
    pool, x, topk_idx, probs, w1, trans_b=True, chunks=8)
a = activation(h) * permuted_probs[:, None]      # 用户自己的 expert 中间部分（Megatron 风格：probs 在这里乘）
out = zero_ep_grouped_gemm_combine(a, w2, handle, trans_b=True)   # [T, H]；weighted=True 时 final 乘 probs
```

- `h`：`[rows, N]`，expert 连续（行 `group_offs[x] .. group_offs[x+1]` 属于本地 expert x），与非融合
  `zero_ep_dispatch` 的 `recv_x` 同一布局，`rows = group_offs[-1]`。
- 拆分版本，与现有 `_post` / `_wait`、`_post` / `_final` 对应，中间可以插其他工作（shared expert）：
  - `zero_ep_dispatch_grouped_gemm_post(pool, x, topk_idx, probs) -> handle`：route + post，SDMA 开始搬。
  - `zero_ep_dispatch_grouped_gemm_wait(handle, w1, trans_b=True) -> (h, permuted_probs, group_lens, group_offs)`
  - `zero_ep_grouped_gemm_combine_post(a, w2, handle, trans_b=True)`：combine post + GEMM。
  - `zero_ep_grouped_gemm_combine_final(handle) -> out`
- autograd：对 `x`、`probs`（经 `permuted_probs`）、`w1`、`a`、`w2` 求导；规则同 ZeroEP：每个 handle 要么反向一次，
  要么在 `no_grad` 下，routing buffer 在 dispatch 的反向末尾释放。
- 非 autograd 的积木挂在 pool 上（GEMM 是单独的 FlyDSL launch，积木只管搬运和协议）：
  - `pool.dispatch(x, topk_idx, probs, chunks=C)` / `pool.replay(x, transfer, chunks=C)`：`chunks > 0` 是 placed transfer；
  - `pool.placed_recv(transfer) -> ZeroEPPlaced`：staging 视图 `x`（`[rows, H]`）、chunk 字、`group_lens` / `group_offs`、
    tile 表和 `info`，给门控 GEMM 用（dispatch 第一次调用时跑 layout，host 等 `received_rows`）；
  - `pool.placed_join(transfer)`：等所有行落地，写 `permuted_probs` 和逆映射，默认释放 staging；
  - `pool.placed_combine_post(y, transfer, counters=None, target=0, grad_permuted_probs=None)` /
    `pool.placed_combine_final(transfer, weighted=False)`。

## 4. 数据流与协议

### 4.1 dispatch + grouped GEMM

```
stream : [dispatch kernel: route | placed post] [layout] [GEMM: chunk 0 tiles .. chunk C-1 tiles] [epilogue kernel]
SDMA   :                                   |== chunk 0 ==|== chunk 1 ==| ... |== chunk C-1 ==|
GEMM   :                                          |-- c0 --|-- c1 --| ...            |-- c(C-1) --|
```

1. **route**：不变（`ep/dispatch.cuh`），给每个 (token, expert) 认领位置、发布 count matrix 和 metadata。
2. **placed post**（新，`ep/gfx1250/post_placed.cuh`）：每个队列一个 block。和现有 post 一样读整个 count matrix、
   算接收端布局，区别是：
   - 不跳过 `kRepeat`，本 rank 自己的行（`g == me`）也作为本卡 `COPY_LINEAR` 发；
   - 外层循环按 chunk，内层按 walk 顺序遍历接收端（保留 `me + i` 起步，让各队列分散在不同接收端上），每个 expert
     仍拿第 `(i + e) % Q` 片保持负载均衡；
   - 发完 (g, c) 后写 `FENCE (me, c, i) = sgen` 到 g（chunk 字在 staging 信号页的 `kStagingChunks` 偏移）；
   - metadata 的拷贝在 meta 队列的行之后，每个队列最后给每个 rank 的到达字 `(me, i)` 做一次 ATOMIC add，与
     ZeroEP 相同；join 等的就是这些到达字（实现时没有另加 meta / done 字）。
3. **layout kernel**（新，1–2 个 block）：只读 count matrix（post 时已经齐了），写 `group_lens` / `group_offs`、combine
   需要的 `cbase` / `ccnt` / `ctok`（现在由 `wait` 的 block 0 写）、chunk 边界，以及按 chunk 顺序排的 tile 表
   `tile -> (expert, mb)`。
4. **GEMM**（FlyDSL，新）：grid 取上界 `n_blocks * (rows / 256 + El)`（host 已知 `rows`，空 tile 用 `live` 掩码，
   沿用 Mega 的直线式写法），tile 按 tile 表顺序：
   - tile (x, mb) 覆盖的行来自源 rank `[s_lo, s_hi]`（同一 expert 内按源 rank 顺序堆叠），线程 `< NR·Q` 各等一个
     `(s, chunk(x), i)` 字 ≥ sgen，然后 agent-scope acquire；
   - A：staging 中 `[offs[x] + 256·mb, offs[x+1])`，`a_rows` 截到本 expert 段尾，**不读段外的行**（段外的行可能还没
     落地，读了会在 cache 里留旧数据）；B：`w1[x]`；C：`h` 对应行，`m_rows` 掩码尾行。
5. **epilogue kernel**：等 metadata 落地后写 `permuted_probs` 和 combine 用的逆映射 `inv[p] = (s, t, k)`（29 位打包，
   存 routing buffer 的本地状态，forward / backward 的两次 combine 共用）；join：等所有 `(s, c, i)` 字和本 rank 的
   `done` 字，然后释放 staging（`release_kernel`），transfer 不再持有 `x`。

本 rank 自己的行默认走本卡引擎（CU 只算 GEMM）；保留一个开关改由 CU 在 layout kernel 里拷（启动更快，M4 调）。

### 4.2 grouped GEMM + combine

```
stream : [combine post: 清零计数器, 写包] [GEMM: tile 写 y, m-block 计数 +1] [final: 等字, Σ_k slot]
SDMA   :            (POLL m-block 0) |== m-block 0 的行 ==|== 1 ==| ...           |== 尾 ==|
```

1. **combine post**（新，`ep/combine_placed.cuh`，GEMM 之前）：先把本次 m-block 计数器清零（上一次 combine 的 final
   已经等过本 rank 各队列的最后一个包，所以旧的 `POLL` 都已结束）。m-block j 按 GEMM 的完成顺序轮流分给队列
   `j % Q`：`POLL_REGMEM(counter[j] ≥ n_blocks)`，然后对它的每一行 p 发 `COPY_LINEAR y[p] -> crecv2_peer[s][seq&1][t][k]`
   （`(s, t, k) = inv[p]`；`s == me` 是本卡拷贝）。每个队列最后给每个 rank 写 `FENCE (me, i) = seq`，写给本 rank
   的那个排在队列最后：本 rank 的 final 等到它，就说明本队列的所有 POLL 和拷贝都已结束。
   反向带 `grad_permuted_probs` 时，CU 先把 gp 按源 rank 散到 `part` 的 fp32 区，引擎按源 rank 成段发（沿用现有
   combine 的做法），排在第一个 POLL 之前。
2. **GEMM**（同一个 FlyDSL launch，epilogue 换一个）：`y` 的 tile 用 system-scope store 写（引擎读），等 store 完成
   后 system-scope `atomic_add(counter[m-block], 1)`。
3. **final**（新）：等所有 `(r, i)` 字 ≥ seq，`out[t] = Σ_{k: topk_idx[t,k] ≥ 0} slot[t][k]`（`weighted` 时乘
   `probs[t][k]`），fp32 按 k 的固定顺序累加，结果按位可复现；带 gp 时同时写 `grad_probs`。最后一个 block 写
   `cdone`，沿用现有"combine c 复用 c − 2 的 buffer"的规则。

`y`（`[rows, H]`，torch allocator）在 final 之后释放。

### 4.3 反向

| forward | backward |
| --- | --- |
| `out = gemm_combine(a, w2)` | ① placed replay `d_out` + GEMM：`dY_perm`（staging）→ `da = dY_perm @ w2`（NN），就是 §4.1 换权重布局；② `dW2 = a^T @ dY_perm`（Turbo 现有 variable-K grouped GEMM，读 staging），完成后释放 staging |
| `h, pp = dispatch_gemm(x, w1)` | ① placed replay `x`（D4）先发；② GEMM + combine：`dX_perm = dh @ w1`（NN），combine 带 `grad_permuted_probs` 得到 `dx`、`dprobs`，就是 §4.2；③ `dW1 = dh^T @ X_perm`（variable-K，读 replay 的 staging），然后释放 staging 和 routing buffer |

replay 复用 dispatch 的 routing、tile 表和逆映射，不需要再走 route 和 layout。

实现细节：`x` 的 replay 用 `chunks=1`（dW1 在 join 之后才读，不需要分 chunk，省掉 FENCE）。`weighted=True` 时
`dY_perm = pp ⊙ dY'`（`dY'` 是 replay 来的输出梯度），按行缩放与 GEMM 可交换：`grad_a = pp ⊙ (dY' @ w2)`，
`dW2` 用 `pp ⊙ a` 与 `dY'` 算，`grad_pp = <dY', y> = <dY' @ w2, a>`，不需要保存 `y`；`grad_pp` 与用户对
`permuted_probs` 的梯度相加后，随 dispatch 反向的 combine（gp 通道）回到 `probs`。

## 5. 内存

| buffer | 大小（T = 4096，H = 7168，K = 8，EP4） | 说明 |
| --- | --- | --- |
| staging（现有） | capacity × 14 KB，capacity 默认 1.5·T·K | 布局不变，只是不再有空洞 |
| staging 信号 | 每个 staging buffer 加 `(s, c, i)` 字：8 × 16 × 32 × 4 B = 16 KB | 现有 4 KB 页扩到 20 KB |
| combine 槽位 `crecv2` | 2 × T × K 行 + fp32 gp，约 940 MB（8192 tokens 约 1.9 GB），对称内存 | 第一次融合 combine 时才分配；不需要 `part` 的行区。EP4 与现有 `crecv` + `part` 持平，EP8 是一半 |
| m-block 计数器、tile 表、逆映射 | < 1 MB | |
| 保存的激活 | `x` 代替 `recv_x` | 每层每个 micro-batch 省 `rows × H × 2 B` |

## 6. 正确性与边界

- **overflow**：沿用 ZeroEP，任一接收端超 capacity 时所有 rank 都不发行；layout 写零行，GEMM 全部空 tile，combine
  不发包但照常写 FENCE，final 输出 0，overflow flag 置位。
- **空 expert / 空 chunk / 某 rank 0 token / `topk_idx = -1`**：chunk 的 FENCE 无论有没有行都写；final 跳过 `-1` 的 k。
- **代际**：所有到达字带 sgen / seq（FENCE 写值而不是累加），所以同一个 pool 上融合和非融合的 dispatch 交替使用
  同一个 staging buffer 时期望值仍然确定；读到比期望大的值时 trap（与现有一致）。
- **可见性**：SDMA 写 → CU 读：等字后 agent-scope acquire（`acquire_from_engines`）；CU 写 → SDMA 读：system-scope
  store + 等 store 完成 + system-scope 计数（与 `StageSignalEpilogue` 相同）。
- **行对齐**：第一期要求 `H * 2 % 256 == 0`（与 `expands_early` 同一条件），保证一行不会和别的 chunk 的行共用 cache
  line；DeepSeek 7168、4096 满足，GPT-OSS 2880 不满足（以后可以退化为等整个源 rank 到齐）。
- **ring 容量**：每队列每次 combine 约 `rows / Q` 个 COPY + `m-blocks / Q` 个 POLL + NR 个 FENCE，`queue_rows` 按
  capacity 重算。
- **stream 规则**：同 ZeroEP，一个 pool 的所有调用在同一个 stream、所有 rank 同序；`x` 在 join 前不可改写
  （transfer 持有它）。
- **Mega 已知问题的规避**：A 用稠密 TDM 读，不走 gather（避开 TDM gather 的 LDS 损坏和 async gather 的 VGPR MSB 问题）；
  空 tile 用 `live` 掩码，不在 TDM 流水外包动态分支。

## 7. 代码布局

| 文件 | 内容 |
| --- | --- |
| `csrc/kernels/zero/ep/gfx1250/post_placed.cuh` | placed post：按 chunk 的队列走法、FENCE |
| `csrc/kernels/zero/ep/placed.cuh` | layout kernel（tile 表、chunk 边界、combine 元数据）、join kernel（`permuted_probs`、逆映射）、POLL 门控的逐行 combine post、K 槽位 final |
| `csrc/kernels/zero/ep/zero_ep.cu`、`common.cuh` | Engine：槽位 buffer、chunk 字偏移、launch、Args 字段（`C`、`slot_peer`、`inv`） |
| `csrc/include/primus_turbo/zero_ep.h`、`csrc/pytorch/zero_ep/` | C++ API 与绑定：`dispatch` / `replay` 的 `chunks`、`placed_layout`、`placed_join`、`set_slot_buffers`、`placed_combine_post` / `_final` |
| `primus_turbo/flydsl/zero_ep/gfx1250/grouped_gemm_kernel.py` | GEMM launch：tile 表、等到达字、计数 epilogue，复用 `nt_gemm_tile` |
| `primus_turbo/pytorch/kernels/moe/zero_ep_impl.py` | `ZeroEPPool`：placed transfer、`crecv2` 与计数器的懒分配 |
| `primus_turbo/pytorch/kernels/moe/zero_ep_grouped_gemm_impl.py` | 两个融合算子的编排（非 autograd） |
| `primus_turbo/pytorch/ops/moe/zero_ep_grouped_gemm.py` | autograd 算子与拆分版本 |
| `tests/pytorch/ops/test_zero_ep_grouped_gemm.py` | 测试（torchrun 启动，同 `test_zero_ep_dispatch.py`） |
| `benchmark/ops/training/bench_zero_ep_grouped_gemm.py` | 基准 |
| `docs/features/zero.md` | 新增 "ZeroEP grouped GEMMs" 一节 |

## 8. 测试与基准

正确性（1 rank、2 rank 共享 GPU 0、4 rank）：

- `h` 与"非融合 `zero_ep_dispatch` 的 `recv_x` + 同一个 FlyDSL tile（不等字）"**逐位相等**；`out` 与 fp32 参考在 bf16
  容差内（final 是 fp32 求和，比现有 combine 先把每 rank 的 partial 舍入到 bf16 更准，所以不和非融合 combine 逐位比）。
- 反向：`dx`、`dprobs`、`dw1`、`dw2` 对 fp32 参考（SNR / allclose，按 `verify-accuracy` skill）。
- 路由：uniform / router / hot；空 expert；`-1` entry；某 rank 0 token；overflow（小 capacity）后输出为 0 且 flag 置位。
- 多个 transfer 在途（两层 × 两个 micro-batch）；同一个 pool 上与非融合 ZeroEP 交替。
- 压力：同一形状连续 1000 次比对（针对 Mega 遇到过的 1/500 级别偶发错误）。

基准（4× MI455X，EP4，tokens 1024 / 2048 / 4096 / 8192 × uniform / router / hot）：

- 单算子：融合 vs "ZeroEP（提前 post）+ Turbo grouped GEMM" vs MegaMoE gfx1250 的同名算子 vs GEMM alone；
- 一个 MoE 层的 forward + backward（两个 micro-batch），按 iteration rules 的要求，收益要在真实训练步上成立。

### 8.1 实测：ZeroMoE vs MegaMoE（M4 之后）

ZeroMoE 指本文两个融合算子加中间的 SwiGLU × probs（激活由调用方给）；MegaMoE 指 `fused_mega_moe`（BF16，gfx1250
kernel，激活是它自带的融合 kernel）。4× MI455X，EP4，H = 7168，F = 2048，top-8，ZeroMoE 在
`optimize/zero_ep_grouped_gemm_gfx1250` 的 67b1c716。三条路径在同一个进程里用同一份权重和路由，每轮轮流跑（抵消功耗墙下
的时钟漂移），每次迭代取各 rank 最大值，7 轮 × 20 次取中位数，每次迭代换 4 套路由里的下一套；各轮中位数的标准差
20–150 µs。两条 ZeroMoE 路径只差激活：eager 是 PyTorch 写的 `silu(gate) * up * probs`（多个逐元素 kernel，M4
的打分用的就是它），融合是 `turbo.ops.swiglu_with_probs`（forward、backward 各一个 kernel）。MegaMoE 的时间里含它
自己的融合激活，对等的比较是"融合"那一列。三条路径的 y 和四个梯度互相的相对误差约 5e-3。

E = 256，M4 的路由（单位 ms，forward / backward / forward + backward；backward 是 forward + backward 减去 no_grad 下
的 forward，同 `quick_test_bench.py` 的 Bwd；比值是对 MegaMoE，eager / 融合）：

| T，路由 | MegaMoE | ZeroMoE，eager 激活 | ZeroMoE，融合激活 | backward 比值 | forward + backward 比值 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048，uniform | 1.75 / 2.83 / 4.58 | 1.32 / 2.70 / 4.02 | 1.24 / 2.40 / 3.64 | 0.956 / 0.847 | 0.878 / 0.795 |
| 2048，router | 1.70 / 2.73 / 4.42 | 1.24 / 2.61 / 3.86 | 1.17 / 2.33 / 3.51 | 0.958 / 0.856 | 0.872 / 0.793 |
| 2048，hot | 1.62 / 2.83 / 4.45 | 1.28 / 2.99 / 4.27 | 1.19 / 2.53 / 3.72 | 1.057 / 0.895 | 0.960 / 0.836 |
| 4096，uniform | 2.62 / 4.44 / 7.06 | 2.16 / 4.20 / 6.36 | 1.98 / 3.77 / 5.75 | 0.946 / 0.849 | 0.902 / 0.814 |
| 4096，router | 2.50 / 4.20 / 6.70 | 2.01 / 4.04 / 6.05 | 1.86 / 3.58 / 5.43 | 0.962 / 0.852 | 0.904 / 0.811 |
| 4096，hot | 2.62 / 4.77 / 7.39 | 2.31 / 4.86 / 7.17 | 2.09 / 4.25 / 6.33 | 1.019 / 0.892 | 0.971 / 0.858 |
| 8192，uniform | 4.43 / 7.52 / 11.95 | 3.93 / 7.37 / 11.30 | 3.56 / 6.47 / 10.03 | 0.980 / 0.860 | 0.946 / 0.839 |
| 8192，router | 4.05 / 7.00 / 11.05 | 3.62 / 7.05 / 10.67 | 3.29 / 6.12 / 9.42 | 1.007 / 0.875 | 0.966 / 0.852 |
| 8192，hot | 4.72 / 8.50 / 13.22 | 4.36 / 8.81 / 13.17 | 3.97 / 7.56 / 11.53 | 1.036 / 0.889 | 0.996 / 0.872 |

MegaMoE 基准的路由（`bench_mega_moe_gfx1250.py`：random 是 N(0, 1) logits 的 softmax top-k，skew 是 rank 0 的
expert 的 logits 加 1），ZeroMoE 的 staging 按最坏情况分配；最后一列是 `docs/design/mega_moe.md` 里 MegaMoE 的
forward + backward（68821ec6，另一个会话）：

| E，T，路由 | MegaMoE | ZeroMoE，eager 激活 | ZeroMoE，融合激活 | backward 比值 | forward + backward 比值 | MegaMoE 文档 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128，4096，random | 2.35 / 3.85 / 6.20 | 2.03 / 3.84 / 5.86 | 1.84 / 3.32 / 5.16 | 0.996 / 0.862 | 0.946 / 0.832 | 6.69 |
| 128，8192，random | 4.08 / 6.98 / 11.06 | 3.76 / 7.00 / 10.76 | 3.38 / 6.10 / 9.48 | 1.004 / 0.874 | 0.973 / 0.858 | 11.78 |
| 128，8192，skew | 9.19 / 17.10 / 26.29 | 9.37 / 17.57 / 26.95 | 8.40 / 15.11 / 23.51 | 1.028 / 0.884 | 1.025 / 0.894 | 27.85 |
| 256，8192，random | 4.46 / 7.62 / 12.08 | 3.96 / 7.42 / 11.38 | 3.57 / 6.54 / 10.11 | 0.974 / 0.858 | 0.942 / 0.837 | |
| 256，8192，skew | 10.48 / 19.18 / 29.66 | 10.40 / 19.59 / 29.99 | 9.36 / 16.67 / 26.03 | 1.021 / 0.869 | 1.011 / 0.878 | |

- 融合激活下 ZeroMoE 在全部 14 个测点都更快：forward + backward 0.79–0.89×，第一张表的 geomean 0.83×。
- eager 激活下第一张表的 geomean 0.93×，只有 skew 慢 1–2.5%：eager 激活的开销随最忙 rank 收到的行数增长（E = 128，
  T = 8192 的 forward + backward 里，eager 比融合多 1.3 ms（random）和 3.4 ms（skew））。
- 差距主要在 forward：eager 激活下第一张表快 8–27%，T 越小越多；skew 下相差在 ±2% 内。
- backward：eager 激活下第一张表 geomean 0.99×（0.95–1.06×），hot / skew 慢 2–6%；融合激活下 14 个测点都更快，
  0.85–0.90×，第一张表 geomean 0.87×。eager 激活的 backward 在第一张表里是 0.3–1.25 ms，skew 下 2.5–2.9 ms。
- 同一会话的 MegaMoE 比文档的数字低 6–7%；不同会话之间只看比值。

## 9. 里程碑

| 阶段 | 内容 | 交付 |
| --- | --- | --- |
| M0 | 可行性实测：① placed dispatch / combine 的 SDMA 速率（EP4，T 1024–8192），以及与一个正在跑的 GEMM 并发时双方的速度；② FlyDSL tile 在 fc1 / fc2（NT、NN）分组形状上的单卡速度，对比 Turbo grouped GEMM；③ 每个 m-block 一个 POLL 的开销 | 数据写进本文 §1，确认 D1 / D2 或调整 |
| M1 | dispatch + grouped GEMM forward | 算子 + 正确性测试 |
| M2 | grouped GEMM + combine forward | 算子 + 正确性测试 |
| M3 | autograd：两个 NN 融合、gp、wgrad、反向重放 `x` | 梯度测试 |
| M4 | 性能迭代（chunk 数与大小、队列走法、tile 顺序、本 rank 行走 SDMA / CU、final 变体），按 `kernel-optimize` skill | 基准 + MoE 层步时 |
| M5 | 文档、CHANGELOG | `docs/features/zero.md` |

状态（第一个 PR）：M0–M3 完成。`tests/pytorch/ops/test_zero_ep_grouped_gemm.py` 在 1 / 2 / 4 rank 通过（h 逐行、
forward、四个梯度对 fp32 参考，相对误差 3–7e-3；两层在途、no_grad、overflow）。一层 fc1 + SwiGLU + fc2
（`bench_zero_ep_grouped_gemm.py`，EP4，E = 256，K = 8，H = 7168，F = 2048）对 ZeroEP + Turbo grouped GEMM：
forward 0.77 / 0.71 / 0.72×，forward + backward 0.90 / 0.88 / 0.84×（T = 2048 / 4096 / 8192）。反向的收益
（5–11%）小于 forward，M4 先拆反向各段（NN dgrad、`x` replay 与 GEMM 的干扰、wgrad）。

## 10. 风险

| 风险 | 应对 |
| --- | --- |
| combine 侧搬运 ≈ fc2 GEMM 时间（EP4，§1.2），尾部暴露 | M0 实测；不行就加"去重 / 预归约"模式（CU 只在 GEMM 结束后对多 entry 的 token 做预归约），或混合（只对单 entry 的 token 逐行发） |
| 首个 chunk 的启动延迟（约 dispatch 时间 / C + post 延迟） | 首个 chunk 取小；推荐用拆分接口提前 post（与现有 ZeroEP 基准的做法一致） |
| 引擎搬运的 HBM 流量拖慢 GEMM | M0 ① 测；必要时减少队列数或限速 |
| 等字的 tile 占着 CU 空转 | tile 按到达顺序 launch；等待用 `s_sleep` 退避 |
| FlyDSL GEMM 与 HIP 协议跨语言维护 | 协议只通过内存字和一张 tile 表交互，接口写成文档化的布局（同 Zero collective GEMM 的 FlyDSL 后端） |

## 11. 已确认的决定

1. D1：逐 (token, k) 放置；M0 实测 combine 侧带宽后再决定是否加"去重 / 预归约"模式（§1.5：融合 combine 已比
   ZeroEP 串行快，第一期不加）。
2. D2：第一期 GEMM 后端用 FlyDSL Mega tile；HIP Zero tile 以后作为第二后端。
3. D4：反向重放 `x`，不持有 forward 的 staging。
4. 第一个 PR 的范围：M0 实测 + forward + backward（M0 到 M3）。
5. combine 两种都支持：默认不加权（Megatron 风格，probs 在激活里乘），`weighted=True` 时 final 乘 probs。
