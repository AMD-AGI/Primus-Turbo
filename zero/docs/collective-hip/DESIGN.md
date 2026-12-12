# Zero* collective GEMM（HIP）设计说明

ZeroAG + GEMM（`out = all_gather(a) @ b.T`）和 GEMM + ZeroRS（`out = reduce_scatter(a @ b.T)`）的纯 HIP 实现。集合通信走 SDMA 引擎，由 GPU 自己下发（`zero/csrc/collective` 的 post / join kernel，协议不变）；GEMM 是 HipKittens 上游 gfx1250 GEMM ladder 的 rung 12（`12_gemm_two_waves`，去掉 cluster）直接移植，套在分层的 Schedule / Epilogue 框架里。FlyDSL 版（`primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py`）保留作对照，和 HIP 版共用 workspace、pusher 和 epoch，HIP 版性能达标后再删。

## 状态

- 容器 `xiaompen_zero103`（镜像 `amdprimus/amdprimus:gfx1250-minimax-poc-rocm10.3.0a20261117-bkc.20261130`，HIP 7.18 / clang 24）里编译通过，478 VGPR，无溢出，LDS 278528 B。HipKittens CDNA5 头文件原样拷贝在 `zero/csrc/hipkittens`（上游 @aa66af16 的 `include/cdna5`，MIT），不再依赖 `3rdparty/hipkittens`。
- 单卡正确性：`zero/tests/test_zero_gemm_gfx1250.py` + `test_zero_collective_poster.py` 53 passed。两个 rank 共用一张卡（`--share-gpu`）时 hip、flydsl、mixed 三个后端全部通过。真正的 2 卡测试在开发机（ctheliosr-rck-g02-e15-01）的 GPU 2、3 上跑不了：这对卡 2→3 方向的 P2P 是坏的（单进程拷贝结果错误或者卡死，RCCL 4 KB 的 all_reduce 也卡住），3→2 方向正常；和代码无关，需要换一台机器测。
- 单卡性能（`bench_zero_gemm_tile.py --tp 4`，20 个 TP4 训练 GEMM，TFLOPS geomean）：HIP op 2441.9、HIP tile 2498.8、FlyDSL Zero* op 2474.4、hipBLASLt 1973.7。和上游 HK rung 12（带 4×4 cluster）在它能跑的形状上持平（llama3-70b gate_up 1398 vs 1412 us，o_proj 81.2 vs 81.4 us）。RS op 比 plain tile 慢 2–8%。
- 优化按 `.cursor/rules/iteration_rules.mdc` 逐轮做，记录在 `agent/workspace/zero_gemm_hip_gfx1250_20261212/`（GEMM tile）和 `agent/workspace/zero_a2a_gemm_hip_gfx1250_20261212/`（a2a 两个 op）。
- 4 卡回归（MI455X，容器 `rccl-test`，2026-12-12，本分支 merge 了 `optimize/zero_gemm_hip_gfx1250_20261212` 之后）：`test_zero_a2a_gemm_gfx1250.py` n = 4 / 3 / 2，`test_zero_collective_gemm_gfx1250.py` 的 share / quick / full × hip / flydsl / mixed 全部通过。性能（us，fused geomean，16K / 32K token；speedup 是对 RCCL + hipBLASLt 串行，overlap = (fgemm + fcomm − fused) / min(fgemm, fcomm)）：

  | op | 条目 | fused | speedup | overlap |
  |---|---|---|---|---|
  | a2a_gemm | 14 | 196.6 | 1.64 | 83% |
  | gemm_a2a | 12 | 218.9 | 1.69 | 69% |
  | ag_gemm `zero_hip` | 10 | 680.7 | 1.39 | 66% |
  | ag_gemm `zero`（FlyDSL GEMM） | 10 | 677.8 | 1.40 | 67% |
  | gemm_rs `zero_hip` | 10 | 528.3 | 1.33 | 75% |
  | gemm_rs `zero`（FlyDSL GEMM） | 10 | 438.7 | 1.61 | 74% |

  a2a 两个 op 和优化 round 8 持平（+0.4%，跨 session 漂移）；ag_gemm / gemm_rs 和当天早上的基线差 ±0.3%。ag_gemm 比 CU 版（`--op cu`，648.0 us）慢约 5%。

## 文件

所有 Zero* 代码都在 `zero/` 下（Python 在 `primus_turbo/zero/`），编进独立扩展 `primus_turbo.zero._C`；`zero/build.sh` 只编这个扩展。下表的 C++ 路径相对 `zero/csrc`。

这个扩展不链 `libprimus_turbo_kernels`、不用 `-fgpu-rdc`，改 Zero 代码不再触发 kernels 库的 LTO 重链。容器里不开 ccache 实测（gfx1250）：改 `zero_gemm_gfx1250.cu` 后 `zero/build.sh` 约 7 s（旧布局下同样的改动要 2 分 20 秒左右）；什么都没改约 3 s；从头编整个扩展约 21 s，其中 `pytorch/bindings.cpp` 占约 18 s。

| 层 | 文件 | 内容 |
|---|---|---|
| HipKittens | `hipkittens/` | 上游 `include/cdna5` @aa66af16 的原样拷贝，不改；更新时整目录重新拷贝。pre-commit 和 license 检查跳过它 |
| 原语 | `gemm/hk_gfx1250.cuh` | include `hipkittens/cdna5/includes.cuh`；tile 类型别名，以及唯一自加的原语 `tdm_load`（从 tile 自己的基址发 TDM） |
| TileConfig | `gemm/tile_config.cuh` | rung 12 的几何和 tile 类型；`Operand`、`TileWork` |
| Mainloop | `gemm/mainloop_gfx1250.cuh` | rung 12 的 K 循环 |
| Schedule | `gemm/schedule.cuh` | `GroupedSchedule`、`AgSchedule`、`RsSchedule`：workgroup→tile、A 的来源、等什么 |
| Epilogue | `gemm/epilogue_gfx1250.cuh` | `for_each_chunk`（遍历 LDS 里暂存的 C）、`StoreEpilogue`、`StageSignalEpilogue`、`AddPartialsEpilogue`、`RsEpilogue` |
| Kernel | `gemm/kernel_gfx1250.cuh` | `zero_gemm_kernel<Cfg, Schedule, Epilogue>` |
| Host | `collective/zero_gemm_gfx1250.cu` | config 表（`Registry<TileConfig>`）、形状检查、三个 launcher |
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
    Mainloop<Cfg>::run(smem, w.a, Operand{b + (int64_t) w.n0 * K, K, N - w.n0}, K, acc);
    // acc 以 bf16 暂存进 LDS（覆盖操作数 stage），然后
    e.template apply<Cfg>(cs, w);            // 写 C / 写 staging + 计数 / 等 partial + 相加
}
```

| op | Schedule | Epilogue |
|---|---|---|
| `zero_gemm`（plain，测试和 bench 用） | `GroupedSchedule` | `StoreEpilogue` |
| `zero_ag_gemm` | `AgSchedule` | `StoreEpilogue` |
| `zero_gemm_rs` | `RsSchedule` | `RsEpilogue` = peer tile 用 `StageSignalEpilogue`，own tile 用 `AddPartialsEpilogue` |

编译进去的 tile 只有一个（`GemmTile` 写作 `(256, 256, 128, 2, 4)`）：256×256，BLOCK_K 128，8 个 wave（每 SIMD 2 个），478 VGPR，无溢出，LDS 278528 B。形状要求：M 是 256 的倍数（AG / RS 还要 `chunks × 256`），K 是 8 的倍数，N 是偶数。

## 各层细节

### TileConfig / Mainloop（HK rung 12，去掉 cluster）

- kernel 算的是转置的 tile：`C^T = B A^T`。kernel 的 A 是我们的 B（N 行），kernel 的 B 是我们的 A（M 行）。累加器 `rt_fl<64, 128, col_l>` 的一个 lane 持有 kernel C 的 8 个连续行，也就是我们 C 一行里的 8 个连续列，所以我们的行优先 C 就是上游的列优先 C。上游的 4×2 wave 网格对我们是 M×N 方向的 2×4，每个 wave 算 128×64。
- LDS：两个 stage，每个 stage 一块 kernel A、一块 kernel B，各 `st<bf16, 256, 128, st_16x32_padded<128, 8>>`（69632 B），按上游顺序 A0、B0、A1、B1 从地址 0 紧挨着放。
- 每个 K block（128）：wave 0 发下一个 block 的 kernel A，wave 1 发 kernel B（TDM，`build_tdm_descriptor_2d` + `emit_tensor_load_to_lds`，用 tile 自己的基址；最后一个 block 发 count 0 的空描述符）；4 个 32 宽子步，两个寄存器 slot 轮换，子步 s 算 slot `s & 1`，同时把子步 s+1 读进另一个 slot；`sched_group_barrier` 把 LDS 读和 WMMA 交织（每组 8 条 WMMA + 6 条读）；最后一个子步的前 12 条 WMMA 在 stage 翻转前发出，和 `wait_tdm` + split barrier（`s_barrier_signal/wait -1`）重叠，其余 20 条在翻转后和下一个 block 的首批读一起发。`lock_simd` 在 kernel 开头。
- K tail：block 数向上取整，越界列由 TDM 的边界读成 0；N tail 同理（B 的越界行读成 0）。

### Epilogue

- kernel 在 K 循环之后把累加器以 bf16 写进 LDS 里的 `CStage`（kernel 视角列优先、按 128 元素补 8，覆盖操作数 stage），barrier 之后交给 Epilogue。
- `for_each_chunk` 是唯一的遍历：每个线程每次取一行里的 8 列（16 B），一个 wave 覆盖一整行 512 B，写回连续。
- 行对齐 16 B（`ldc % 8 == 0`、基址 16 B 对齐）且 8 列都在 `n_valid` 内时整块写，否则按 bf16x2 逐对写（N 是偶数）。
- `StageSignalEpilogue`（RS peer tile）：system scope 写 staging（每块两次 8 B）→ `wait_mem_all` → barrier → thread 0 对该 chunk 的 counter 做 system scope `atomic_add 1`（counters 为空则不计数）。
- `AddPartialsEpilogue`（RS own tile）：前 `R-1` 个线程各等一个 peer 的 flag `flags[src * 64 + chunk] >= epoch`（epoch 为 0 不等）→ barrier → system scope 读 bank 里每个 peer 的 partial（每块两次 8 B），fp32 相加后写 out。本 rank 的 partial 先取整成 bf16（和 peer 的 partial 一样）。

### Schedule（tile 顺序，照搬 FlyDSL）

- `GroupedSchedule`：GROUP_M 超块（`group_m` 个 m-block 一组，组内 m 最快）。
- `AgSchedule`（FlyDSL `ag_gemm_kernel.py` 的 `HEAD == 0` 分支）：先算本 rank 的 m-block，再按 chunk 依次算 peer `rank+1, rank+2, ...`。`seg_swizzle`（N ≤ 8192 时默认开）让 GROUP_M 不跨到达段。peer tile 的 A 行来自 bank 的 `src * M + row`，等 `flags[src * 64 + chunk] >= epoch`（thread 0 spin + barrier）。C 行是 `src * M + row`。
- `RsSchedule`（FlyDSL `_launch_rs_sdma`）：先按 chunk 算所有 peer 的 tile（staging slot s 对应 rank `rank+1+s`），再按 chunk 算自己的 tile，每个 chunk 内 GROUP_M。A 行是 `dst * M + row`。

### Python 层

- Heap 布局（每个 rank 相同）：`[6 × 2^15 个 int64 flag][bank 0][bank 1]`；`AG_FLAG_REGION = 0`、`RS_FLAG_REGION = 1`、`AG_HEAD_FLAG_REGION = 2`；bank 按 64 KB 对齐。第 e 次调用用 bank `e & 1`，flag 写成 e，等待条件 `flag >= e`。SymmetricMemory 创建时清零。piece `(src, c)` 的 flag 在 `src * MAX_CHUNKS + c`（`MAX_CHUNKS = 64`，C++ 里是 `kMaxChunks` / `flag_slot`），与本次调用的 `chunks` 无关：以前是 `src * chunks + c`，R ≥ 3 时领先一次调用、`chunks` 不同的 rank 会写到慢 rank 正在等的另一个 `(src, c)` 上，让它提前读 bank（`check_flag_alias` 在 4 卡上确定性复现过，hip 和 flydsl 都中）。HIP、FlyDSL（`_ag_tile`、`gemm_rs_sdma`，以及共用这两个 kernel 的 host `sdma` 路径）一起改。
- `get_zero_workspace` 按需几何扩容（先分配新的再释放旧的），graph capture 期间扩容会报错。
- `ZeroPusher` 记录 epoch，并负责 post / join。HIP 和 FlyDSL 两个后端共用同一个 pusher，所以可以在一个 group 上混用（测试 `--backend mixed`）。
- **计数器修复**：SDMA 的 POLL 判断的是 counter 的低 32 位 `== counter_target`，一次 post 的所有 chunk 用同一个目标值。原 FlyDSL pusher 的 64 个 counter 共用一份累计值，且目标取 `counts[0]`。同一个 group 上前后两次 RS 的 `chunks` 不同（例如测试里先 1 后 2）时，各个 counter 的累计值不再相等，后面的 POLL 永远等不到。现在每种 `chunks` 一组独立的 counter（`ZeroPusher.counters(chunks)`），同组内每次调用每个 counter 加同样的数，所以始终相等；累计值接近 2^32 时换一组新的。FlyDSL 的 RS kernel 不管 `parts` 都会给 counter 加数，所以 FlyDSL 的 `parts="gemm"` 改为传一个临时 counter。
- `parts`：`"gemm"` 只跑 GEMM（epoch = 0 不等待，counters = 0 不计数），`"comm"` 只跑 push / join，两者的输出都不对，仅供 bench 拆分时间用。

## HipKittens 移植说明

- 用拷贝过来的上游头文件（`zero/csrc/hipkittens`，@aa66af16 的 `include/cdna5`），K 循环照搬 `kernels/cdna5/gemm/bf16fp32/gfx1250/12_gemm_two_waves.cpp`。和上游的不同只有：
  1. 没有 4×4 cluster 和 TDM multicast（上游要求 M、N 是 1024 的倍数；这里任意 tile 数都能跑）。开头的 `cluster::sync` 换成 workgroup barrier，循环里去掉 `cluster::arrive / wait`。
  2. TDM 从每个 tile 自己的 A / B 基址发（AG 的 peer tile 从 bank 读），不经过 `gl`。
  3. 转置计算（见上），因为 Zero 的 C 是行优先。
  4. K 不要求是 128 的倍数（block 数向上取整，越界读 0）。
  5. Epilogue 是 Zero 自己的（staging、计数、加 partial），从 LDS 里暂存的 C 读。

## 优化旋钮在哪

| 旋钮 | 层 / 文件 | 现状 |
|---|---|---|
| WMMA / LDS 读交织（`kPinWmma`、`kPreBar`） | `mainloop_gfx1250.cuh` | 上游调好的 8 / 12 |
| cluster + TDM multicast | `mainloop_gfx1250.cuh`、`schedule.cuh`（cluster 内的 tile 要在同一到达段） | 未做，上游 rung 09 约 +4% |
| tile 顺序（GROUP_M、seg_swizzle、XCD 重映射） | `schedule.cuh` | GROUP_M + seg_swizzle |
| 写回方式（cache policy、non-temporal） | `for_each_chunk`、`store_chunk` | 每 lane 16 B；RS staging 用 system scope |
| RS partial 读的批量化 | `AddPartialsEpilogue` | 每块每 peer 两次 8 B |

## 偏离计划的地方

- 第一版自己移植了一份 HK 原语（当时锁定的 HK 版本在 clang 24 下编译不过）；现在已删除，直接用上游 CDNA5 头文件和 rung 12。
- 计划第一版要求 `N % tile_n == 0`；实际支持 N tail（N 为偶数即可）。这样 HIP 版可以跑和 FlyDSL 版一样的测试用例（N = 1000、K = 576 等）。
- LDS 用静态 `__shared__`（和 MLA kernel 一样），不用 dynamic shared memory + `hipFuncSetAttribute`。
- 计划里分开的 `StageSignalEpilogue` / `AddPartialsEpilogue` 保留，另加一个 `RsEpilogue` 按 tile 的 own / peer 二选一（一个 RS launch 里两种 tile 都有）。
- `ZeroPusher` 的计数器按 `chunks` 分组（修 bug，见上）；这改变了 FlyDSL 版的 pusher 行为，FlyDSL 的 `parts="gemm"` 改为传临时 counter。
- 绑定不切换设备，而是检查张量在当前设备上（launch 在当前 stream）。
