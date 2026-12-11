# Zero* collective GEMM（HIP）设计说明

ZeroAG + GEMM（`out = all_gather(a) @ b.T`）和 GEMM + ZeroRS（`out = reduce_scatter(a @ b.T)`）的纯 HIP 实现。集合通信走 SDMA 引擎，由 GPU 自己下发（`zero/csrc/collective` 的 post / join kernel，协议不变）；GEMM 是从 HipKittens gfx1250 GEMM 移植过来的分层 tile 框架。FlyDSL 版（`primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py`）保留作对照，和 HIP 版共用 workspace、pusher 和 epoch，HIP 版性能达标后再删。

## 状态

- 全部代码在容器 `xiaompen_zero`（hipcc ROCm 7.17 / clang 24）里按正式构建参数编译通过，`-Wall` 无 warning，没有寄存器溢出（见下方资源表）。
- 单卡正确性：`zero/tests/test_zero_gemm_gfx1250.py` 在 MI455X 上通过（70 passed，1 个形状因不是整 tile 跳过）。share-gpu 测试和 4 卡测试还没跑，步骤见 [PROMPT_4GPU.md](./PROMPT_4GPU.md)。
- 单卡性能基线（`bench_zero_gemm_tile.py`，TP4 的 20 个训练 GEMM，seq 16384 / 32768，geomean）：HIP tile 1048.7 us（1070 TFLOPS）；FlyDSL Zero* op 445.6 us（2517 TFLOPS），比 HIP 快 2.5 倍，也比 hipBLASLt（486.0 us）快 8%。按形状看，HIP op 比 FlyDSL op 慢 2.2–2.7 倍，原因见下面“与 FlyDSL `gemm_nt_tile` 的差距”。HIP 的 RS op（`zero_gemm_rs`，1 rank）比单独的 tile 还慢 11%，AG op 和 tile 相同。
- 第一轮只求架构清楚、结果正确，不设性能门槛。之后的优化按 `.cursor/rules/iteration_rules.mdc` 逐轮做，基线指标是 `bench_zero_gemm_tile.py` 的 geomean。

## 文件

所有 Zero* 代码都在 `zero/` 下（Python 在 `primus_turbo/zero/`），编进独立扩展 `primus_turbo.zero._C`；`zero/build.sh` 只编这个扩展。下表的 C++ 路径相对 `zero/csrc`。

这个扩展不链 `libprimus_turbo_kernels`、不用 `-fgpu-rdc`，改 Zero 代码不再触发 kernels 库的 LTO 重链。容器里不开 ccache 实测（gfx1250）：改 `zero_gemm_gfx1250.cu` 后 `zero/build.sh` 约 7 s（旧布局下同样的改动要 2 分 20 秒左右）；什么都没改约 3 s；从头编整个扩展约 21 s，其中 `pytorch/bindings.cpp` 占约 18 s。

| 层 | 文件 | 内容 |
|---|---|---|
| 原语 | `gemm/hk_prims_gfx1250.cuh` | 移植的 HipKittens 原语：Slab、`tdm_load_slab`、`load_operand`、`wmma` / `mma_ABt`、`wait_tensorcnt`、`wg_sync`、`set_expert` / `wait_alu` |
| TileConfig | `gemm/tile_config.cuh` | 编译期几何、寄存器 / LDS tile 类型、LDS 布局；`Operand`、`TileWork` |
| Mainloop | `gemm/mainloop_gfx1250.cuh` | K 循环：TDM 全局→LDS，LDS→WMMA 操作数，WMMA |
| Schedule | `gemm/schedule.cuh` | `GroupedSchedule`、`AgSchedule`、`RsSchedule`：workgroup→tile、A 的来源、等什么 |
| Epilogue | `gemm/epilogue_gfx1250.cuh` | `for_each_pair`（累加器遍历）、`StoreEpilogue`、`StageSignalEpilogue`、`AddPartialsEpilogue`、`RsEpilogue` |
| Kernel | `gemm/kernel_gfx1250.cuh` | `zero_gemm_kernel<Cfg, Schedule, Epilogue>` |
| Host | `collective/zero_gemm_gfx1250.cu` | config 表（`Registry<Tile256, Tile64>`）、形状检查、三个 launcher |
| C API | `collective/zero_collective.h` | `GemmTile`、`AgGemmArgs`、`RsGemmArgs`、`gemm` / `ag_gemm` / `gemm_rs` |
| 公共 | `sdma/sys_sync.cuh` | system scope 的 load / store / atomic、`wait_mem_all`、`spin_until_ge`（带超时打印） |
| 绑定 | `pytorch/zero_collective.{hpp,cpp}`、`pytorch/bindings.cpp` | `primus_turbo.zero._C.collective.gemm_tiles / gemm / ag_gemm / gemm_rs` |
| Python | `primus_turbo/zero/collective_gemm.py` | `ZeroWorkspace`、`ZeroPusher`、`zero_gemm`、`zero_ag_gemm`、`zero_gemm_rs`（不依赖 FlyDSL） |
| 测试 | `zero/tests/test_zero_gemm_gfx1250.py` | 单卡：tile 本身，以及手工填 bank 的多 rank AG / RS launch |
| 测试 | `zero/tests/test_zero_collective_gemm_gfx1250.py` | 多 rank：`--backend hip|flydsl|mixed` |
| Bench | `zero/benchmark/bench_zero_gemm_tile.py` | 单卡：HIP tile vs hipBLASLt vs FlyDSL grouped NT（一组） |
| Bench | `benchmark/ops/training/bench_ag_gemm_gfx1250.py`、`bench_gemm_rs_gfx1250.py` | 加 `--op zero_hip`；FlyDSL 改为 lazy import |

## Kernel 组合

一个 kernel 模板，三个策略类型，op 之间只换 Schedule 和 Epilogue：

```cpp
template <class Cfg, class Schedule, class Epilogue>
__global__ __launch_bounds__(Cfg::kThreads, 1) void zero_gemm_kernel(const bf16 *b, int N, int K, Schedule s, Epilogue e) {
    __shared__ __attribute__((aligned(1024))) char smem[Cfg::kLdsBytes];
    const TileWork w = s.tile(blockIdx.x);   // 哪个 tile；A 来自 a 还是 bank；C 写到哪
    s.wait(w);                               // AG 的 peer tile：等 flag；其他：空
    typename Cfg::Acc acc;
    Mainloop<Cfg>::run((hk::lds_char *) smem, w.a, Operand{b + (int64_t) w.n0 * K, K, N - w.n0}, K, acc);
    e.template apply<Cfg>(acc, w);           // 写 C / 写 staging + 计数 / 等 partial + 相加
}
```

| op | Schedule | Epilogue |
|---|---|---|
| `zero_gemm`（plain，测试和 bench 用） | `GroupedSchedule` | `StoreEpilogue` |
| `zero_ag_gemm` | `AgSchedule` | `StoreEpilogue` |
| `zero_gemm_rs` | `RsSchedule` | `RsEpilogue` = peer tile 用 `StageSignalEpilogue`，own tile 用 `AddPartialsEpilogue` |

编译进去的 tile（`zero_gemm_gfx1250.cu` 的 `Tiles`，第一个是默认）：

| TileConfig | 用途 | VGPR | 溢出 | LDS / block | occupancy (waves/SIMD) |
|---|---|---|---|---|---|
| `<256, 256, 32, 4, 2>` | 默认，和 FlyDSL 的几何相同 | 325（RS 330） | 0 | 100352 B | 3 |
| `<64, 64, 32, 2, 2>` | HK ladder 原配置，小形状和调试 | 71（RS 82） | 0 | 74240 B | 4 |

加一个 config：在 `zero_gemm_gfx1250.cu` 里定义 `using TileX = TileConfig<...>;`，加进 `Registry<...>`；Python 侧 `gemm_tiles()` 自动列出，`tile=` 传入即可。不支持的 tile 会报错并列出已编译的。

## 各层细节

### TileConfig

`TileConfig<TM, TN, TK, WM, WN, STAGES = 2, EXPERT = false, REUSE = false>`：

- workgroup 算 `TM × TN`，`WM × WN` 个 wave，每个 wave 算 `(TM/WM) × (TN/WN)`，即 `H × W` 个 16×16 WMMA 块。
- K 方向每个 stage 放 `TK`，由若干 32 宽的 slab 组成（一个 slab 对应一次 WMMA K 步、一次 TDM）。
- LDS：A 的所有 stage 从 0 开始，B 从 A 之后的第一个 64 KB 段开始（gfx1250 LDS 5 个 64 KB 段，不同段的操作数走不同端口）。静态 `__shared__` 是 kernel 唯一的 LDS 分配，所以从地址 0 开始，段对齐成立。

### Slab 布局（HK `st_bf<R, 32>`，shape `st_16x32_padded<128, 8>`）

- 一行恰好是一个 16×32 subtile 的宽度，所以 TDM 的行优先写入就是 HK 的 subtile-major 布局。TK 因此由 32 宽 slab 拼成，一个 slab 一次 TDM。
- 每 256 B 后补 16 B：`padded(flat) = flat + flat / 128 * 8`（元素），`sizeof(Slab<256>) = 17408 B`。补齐是为了让 `load_operand` 的 16 B 读不冲突 bank。

### Mainloop

- wave 0 发 A 的 slab，wave 1 发 B 的 slab（TDM，`tensor_load_to_lds`）。
- `STAGES` 个 K 步在途：第 k 步计算时，第 `k + STAGES - 1` 步的传输在后台。
- 每个 K 步一次 workgroup barrier（`wg_sync`：`s_wait_dscnt 0` + `__syncthreads`），它同时保证：
  1. 生产者已经等完要读的那一步（`wait_tensorcnt<(STAGES-2)*slabs>`，最后几步 `<0>`）；
  2. 所有 wave 已读完要被覆盖的 stage。
- 每个 slab：`load_operand` 取 H 个 A 块和 W 个 B 块（每块两条 `ds_load_b128`），再 `mma_ABt`。
- `mma_ABt` 的顺序：B 块在外层，A 块在内层按 zigzag 走（`n = (m & 1) ? H-1-s : s`），相邻两条 WMMA 共用一个操作数。`REUSE` 打开时设置 WMMA 的 operand reuse hint。
- `EXPERT` 打开时整个 K 循环在 expert scheduling 模式（`s_setreg` 写 2），每个 slab 的操作数加载前 `wait_alu`。

ISA 检查（256 tile，plain）：TDM D# word 0 = `0x7510000`，tile1 = 256 行，stage 步长 `0x4400`（17408），B 在 `0x10000`；每个 K 步 1 次 `s_wait_tensorcnt 0` + 1 次 barrier + 32 条 `v_wmma_f32_16x16x32_bf16`。

### WMMA 寄存器布局

- 操作数（`bf16x16`）：lane L 持有行 `L % 16`、列 `[16 (L/16), +16)`。这和 HK 的 load 一致；A 和 B 用同一个 lane→k 映射，只要两边相同，K 的排列对结果没有影响。
- 累加器（`f32x8`）：元素 i 是行 `i + 8 (L/16)`、列 `L % 16`。

### Epilogue

- `for_each_pair` 是唯一的累加器遍历：每一对行 (2k, 2k+1) 由相邻两个 lane 交换一个值（`__shfl_xor(..., 1)`），偶数 lane 拿到行 2k 的 (c, c+1)，奇数 lane 拿到行 2k+1 的，每个 lane 写一个 packed bf16x2（4 B）。以后要改成向量化或经 LDS 转置的写法，只改这里。
- N 方向按列遮罩（`col >= n_valid` 不写），所以 N 只要是偶数。
- `StageSignalEpilogue`（RS peer tile）：system scope 写 staging → `wait_mem_all` → barrier → thread 0 对该 chunk 的 counter 做 system scope `atomic_add 1`（counters 为空则不计数）。
- `AddPartialsEpilogue`（RS own tile）：前 `R-1` 个线程各等一个 peer 的 flag `flags[src * chunks + chunk] >= epoch`（epoch 为 0 不等）→ barrier → system scope 读 bank 里每个 peer 的 partial，fp32 相加后写 out。

### Schedule（tile 顺序，照搬 FlyDSL）

- `GroupedSchedule`：GROUP_M 超块（`group_m` 个 m-block 一组，组内 m 最快）。
- `AgSchedule`（FlyDSL `ag_gemm_kernel.py` 的 `HEAD == 0` 分支）：先算本 rank 的 m-block，再按 chunk 依次算 peer `rank+1, rank+2, ...`。`seg_swizzle`（N ≤ 8192 时默认开）让 GROUP_M 不跨到达段。peer tile 的 A 行来自 bank 的 `src * M + row`，等 `flags[src * chunks + chunk] >= epoch`（thread 0 spin + barrier）。C 行是 `src * M + row`。
- `RsSchedule`（FlyDSL `_launch_rs_sdma`）：先按 chunk 算所有 peer 的 tile（staging slot s 对应 rank `rank+1+s`），再按 chunk 算自己的 tile，每个 chunk 内 GROUP_M。A 行是 `dst * M + row`。

### Python 层

- Heap 布局（每个 rank 相同）：`[6 × 2^15 个 int64 flag][bank 0][bank 1]`；`AG_FLAG_REGION = 0`、`RS_FLAG_REGION = 1`、`AG_HEAD_FLAG_REGION = 2`；bank 按 64 KB 对齐。第 e 次调用用 bank `e & 1`，flag 写成 e，等待条件 `flag >= e`。SymmetricMemory 创建时清零。
- `get_zero_workspace` 按需几何扩容（先分配新的再释放旧的），graph capture 期间扩容会报错。
- `ZeroPusher` 记录 epoch，并负责 post / join。HIP 和 FlyDSL 两个后端共用同一个 pusher，所以可以在一个 group 上混用（测试 `--backend mixed`）。
- **计数器修复**：SDMA 的 POLL 判断的是 counter 的低 32 位 `== counter_target`，一次 post 的所有 chunk 用同一个目标值。原 FlyDSL pusher 的 64 个 counter 共用一份累计值，且目标取 `counts[0]`。同一个 group 上前后两次 RS 的 `chunks` 不同（例如测试里先 1 后 2）时，各个 counter 的累计值不再相等，后面的 POLL 永远等不到。现在每种 `chunks` 一组独立的 counter（`ZeroPusher.counters(chunks)`），同组内每次调用每个 counter 加同样的数，所以始终相等；累计值接近 2^32 时换一组新的。FlyDSL 的 RS kernel 不管 `parts` 都会给 counter 加数，所以 FlyDSL 的 `parts="gemm"` 改为传一个临时 counter。
- `parts`：`"gemm"` 只跑 GEMM（epoch = 0 不等待，counters = 0 不计数），`"comm"` 只跑 push / join，两者的输出都不对，仅供 bench 拆分时间用。

## HipKittens 移植说明

- 锁定版本的 HK 头文件（`3rdparty/hipkittens` @a288366）在 clang 24 下编译不过：`udna1/types/types.cuh` 引用了不存在的 `st_16x64`；`tensor_load_to_lds` 在 clang 24 是 6 个参数，HK 传 5 个。所以只把用到的原语移植进 `hk_prims_gfx1250.cuh`（和仓库里 gfx1250 MLA 的 HK kernel 做法一致），不 include HK 库。
- TDM 描述符按已在硅片上跑通的 MLA kernel（`csrc/kernels/attention/hipkittens/gfx1250_mla`）编码，和 HK 有两处不同：
  1. 行 stride 的单位是**元素**，不是字节；
  2. pad interval 的编码是 `log2(dwords) - 1`，不是 `log2(dwords)`。
- 来源对应：`Slab` ← `st_bf<R, 32>`；`tdm_load_slab` ← `load_tdm`；`load_operand` ← `load(rt_bf<.., rt_16x32>, st)`；`mma_ABt` ← `mma_ABt`；`set_expert` / `wait_alu` ← `sched::set_expert` / `sched::wait_alu`；pipeline ← `gemm_expert.cpp`（骨架）+ `gemm_tdm_arrive.cpp`（TDM 写法，显式 wait + barrier，不用 D# auto-arrive）。

## 优化旋钮在哪

| 旋钮 | 层 / 文件 | 现状 |
|---|---|---|
| tile 几何、wave 划分 | `TileConfig` 参数 + `zero_gemm_gfx1250.cu` 的 `Registry` | 256×256×32（4×2）、64×64×32（2×2） |
| stage 数（多级 buffer） | `TileConfig::STAGES`，`Mainloop` 已支持任意 ≥ 2 | 2 |
| expert scheduling | `TileConfig::EXPERT` → `Mainloop` | 关 |
| WMMA operand reuse hint | `TileConfig::REUSE` → `hk::mma_ABt` | 关 |
| TK / slab 数（每个 barrier 摊多少 WMMA） | `TileConfig::TK` | 32（每 K 步 1 个 slab） |
| 发射顺序、fragment ring、LDS 读与 WMMA 交织 | `Mainloop::run` | 未做 |
| LDS 段分配 | `TileConfig::kBOffset` | B 放在 A 后的第一个 64 KB 段 |
| 写回方式（向量化 / LDS 转置 / cache policy） | `for_each_pair`、`store_tile` | 每 lane 4 B；RS staging 用 system scope |
| tile 顺序（GROUP_M、seg_swizzle、XCD 重映射） | `schedule.cuh` | GROUP_M + seg_swizzle |
| RS partial 读的批量化 | `AddPartialsEpilogue` | 逐对读 |

## 与 FlyDSL `gemm_nt_tile` 的差距（后续优化起点）

FlyDSL 的 Zero 版 GEMM 用 `gemm_nt_tile.nt_gemm_tile` / grouped NT kernel 的 shipped 配置。HIP 版第一轮缺的东西：

1. **tile_k**：FlyDSL 默认 128（K % 128 ≠ 0 时 64），HIP 版是 32。每个 K 步一次 barrier，HIP 版的 barrier 是 FlyDSL 的 4 倍。改 TK 只需换 TileConfig，但 LDS 要重新排：256×256 tile、TK = 128、2 stage 时 A、B 各 139264 B，紧挨着放共 278528 B，在 320 KB 以内；按现在的规则把 B 对齐到下一个 64 KB 段则是 335872 B，超出上限（`static_assert` 会报），所以要先放宽 `kBOffset` 的段对齐。
2. **split_bar**：FlyDSL 把 K 步拆成子步，barrier 推迟一个子步；HIP 版每个 K 步一次完整 barrier。
3. **fragment ring**（深度 2）：FlyDSL 在算当前子步时预取下一子步的 fragment；HIP 版先读完一个 slab 的全部操作数再算。
4. **issue_first**：FlyDSL 在 K 步开头就发下一步的 TDM；HIP 版在 barrier 后发（位置相同，但没和 fragment 读交织）。
5. **lds_cosched**：每条 WMMA 配一次 fragment 读，交织调度；HIP 版没有。
6. **epilogue**：FlyDSL 经 LDS 转一次，每 lane 写 16 B 连续数据；HIP 版每 lane 写 4 B。RS 的 C 用 `CPOL_SYSTEM_STREAM`（non-temporal），partial 读按 `c_add_batch` 批量发；HIP 版是 system scope 但不是 non-temporal，partial 逐对读。
7. **expert scheduling / operand reuse**：HK `gemm_expert` 的关键手段，HIP 版留了开关但默认关，需要先在正确性基础上逐个打开验证。
8. **形状**：HIP 版要求 M 是 `tile_m`（AG / RS 还要 `chunks × tile_m`）的倍数、K 是 32 的倍数、N 是偶数（N tail 已支持）。M tail 未做。
9. **其他 FlyDSL 有、HIP 版没有的**：XCD 重映射、persistent workgroup、TDM multicast、dead tile 处理（HIP 版没有 dead tile，grid 恰好等于 tile 数）。

## 偏离计划的地方

- 计划写的是 include HK 的 `udna1` 头文件；实际是移植进单个头文件，原因见上。
- TDM 描述符的两处修正（stride 单位、pad 编码）。
- 计划第一版要求 `N % tile_n == 0`；实际支持 N tail（N 为偶数即可）。这样 HIP 版可以跑和 FlyDSL 版一样的测试用例（N = 1000、K = 576 等）。
- LDS 用静态 `__shared__`（和 MLA kernel 一样），不用 dynamic shared memory + `hipFuncSetAttribute`。
- 计划里分开的 `StageSignalEpilogue` / `AddPartialsEpilogue` 保留，另加一个 `RsEpilogue` 按 tile 的 own / peer 二选一（一个 RS launch 里两种 tile 都有）。
- expert scheduling 和 operand reuse 做成 TileConfig 的开关，默认关（先保证正确）。
- `ZeroPusher` 的计数器按 `chunks` 分组（修 bug，见上）；这改变了 FlyDSL 版的 pusher 行为，FlyDSL 的 `parts="gemm"` 改为传临时 counter。
- 绑定不切换设备，而是检查张量在当前设备上（launch 在当前 stream）。
