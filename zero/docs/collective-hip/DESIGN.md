# Zero* collective GEMM（HIP）设计说明

ZeroAG + GEMM（`out = all_gather(a) @ b.T`）和 GEMM + ZeroRS（`out = reduce_scatter(a @ b.T)`）的纯 HIP 实现（gfx1250；gfx950 见文末“gfx950（MI355X）”一节）。集合通信走 SDMA 引擎，由 GPU 自己下发（`zero/csrc/collective` 的 post / join kernel，协议不变）；GEMM 是 HipKittens 上游 gfx1250 GEMM ladder 的 rung 12（`12_gemm_two_waves`，去掉 cluster）直接移植，套在分层的 Schedule / Epilogue 框架里。FlyDSL 版（`primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py`）保留作对照，和 HIP 版共用 workspace、pusher 和 epoch，HIP 版性能达标后再删。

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
| HipKittens | `hipkittens/` | 上游 @aa66af16 的 `include/cdna5`（gfx1250）和 `include/cdna4`（gfx950）原样拷贝，不改；更新时整目录重新拷贝。pre-commit 和 license 检查跳过它 |
| 原语 | `gemm/hk_<arch>.cuh` | include `hipkittens/<cdna>/includes.cuh`；gfx1250 另有 tile 类型别名和唯一自加的原语 `tdm_load`（从 tile 自己的基址发 TDM） |
| Operand（共用） | `gemm/operand.cuh` | `Operand`、a2a 的 `A2aWalk` / `A2aOperand` / `A2aBOperand`、`TileWork` |
| TileConfig | `gemm/tile_config_<arch>.cuh` | 每个架构的几何和 tile 类型（gfx1250：rung 12） |
| Mainloop | `gemm/mainloop_<arch>.cuh` | K 循环（gfx1250：rung 12；gfx950：HK CDNA4 bf16 GEMM） |
| Schedule（共用） | `gemm/schedule.cuh` | `GroupedSchedule`、`AgSchedule`、`RsSchedule`、a2a 的两个：workgroup→tile、A 的来源、等什么 |
| Epilogue（共用） | `gemm/epilogue.cuh` | `for_each_chunk`（遍历 LDS 里暂存的 C）、`StoreEpilogue`、`StageSignalEpilogue`、`AddPartialsEpilogue`、`RsEpilogue`、`GemmA2aEpilogue` |
| Kernel | `gemm/kernel_<arch>.cuh` | `zero_gemm_kernel<Cfg, Schedule, Epilogue>` 和 `launch_tiles` |
| Host（共用） | `collective/zero_gemm_launch.cuh` | 形状检查、`Registry`、各 op 的 launcher（`GemmOps<Registry<TileConfig>>`） |
| Host | `collective/zero_gemm_<arch>.cu` | include 本架构的 kernel，把 C API 转给 `GemmOps` |
| SDMA | `sdma/arch.cuh`、`sdma/<arch>/{arch,packets}.cuh`、`sdma/sdma_queue.cuh` | 架构层（wave 宽、wait、doorbell 前后的序）、SDMA 包（gfx1250 7.x / gfx950 4.4）、KFD queue（取自 ZeroEP 的 gfx950 移植） |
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

## gfx950（MI355X）

分支 `feat/zero_collective_gemm_gfx950`，从 `optimize/zero_gemm_hip_gfx1250_20261212` @a084b100 拉出，按 `PROMPT_GFX950.md` 的顺序做：poster → 单卡 tile → 多卡正确性 → 性能基线（优化轮还没开始）。gfx950 和 gfx1250 共用一套源码：架构差异放在 `sdma/<arch>/`、`gemm/*_<arch>.cuh` 和 `collective/zero_gemm_<arch>.cu`，其余（Schedule、Epilogue、Operand、host launcher、poster、Python 层）共用。一次构建只针对一个架构：`setup.py` 按 `GPU_ARCHS` 选 gfx1250 或 gfx950，加 `-DPRIMUS_TURBO_GFX1250` / `-DPRIMUS_TURBO_GFX950`，`*_gfx1250.cu` / `*_gfx950.cu` 只在对应架构编译；`GPU_ARCHS=gfx950 zero/build.sh`。

### SDMA 和 queue

- 包格式（`sdma/gfx950/packets.cuh`，SDMA 4.4，取自 ZeroEP 的 gfx950 移植）：COPY_LINEAR op 1（DW2 为 0）、FENCE op 5、POLL_REGMEM op 8 | func << 28 | mem_poll（func 3 是 `==`，5 是 `>=`）、ATOMIC op 10 | ADD64 << 25；没有 CPV / cache-policy 位。COPY_LINEAR 一包最多 4 MiB（`kMaxCopyLinearBytes`，gfx1250 是 64 MiB），更大的 piece 拆成多包（Python 侧 `_max_copy_bytes()`）。
- doorbell 前的 `release_to_engines()`：gfx950 只等 store 完成（ring 在 uncached 显存里），不做 system release（那会在每次 post 时写回整个 XCD 的 L2）。
- 引擎：kernel 写的 doorbell 只能启动偶数号引擎的 user queue（ROCM-32598）；每条 xGMI 链路用 KFD 推荐的偶数引擎（`link_engine`，`RecSdmaEngIdMask`）。`ZeroWorkspace` 收集每个 rank 的 KFD node；`ZeroPusher` 默认每个 peer 一个 queue（`num_queues = R - 1`），queue i 在通向 peer i 的链路引擎上。piece (j, c) 进 queue (c P + j) % Q，所以默认每个 piece 都走自己链路的引擎，push 协议和 gfx1250 一样。
- 多于 P 个 queue 时（测试用 1 / 3 / 16 个），第 r = i // P 轮的 queue 依次换到后面 r 个偶数引擎上。KFD 每个引擎只给 8 个 user queue，整张卡所有进程共用（含 ROCr 自己的拷贝，所以 Zero* 进程要 `HSA_ENABLE_SDMA=0`），16 个 queue 加接收端 poster 的 queue 堆在 1–2 个链路引擎上会建不出来。引擎数从 KFD node 读（`num_engines` = `NumSdmaEngines + NumSdmaXgmiEngines`），不写死 16。
- gfx1250 不变：8 个 queue，queue i 在引擎 `(first_engine + i) % 16`。

### 内存序

gfx950 每个 XCD 一个 L2，引擎的读写不经过这些 L2。Heap（flag + bank）是普通 `hipMalloc` 显存（经 L2）；SDMA ring 和 `done` 字是 uncached。

| 方向 | 数据 | 做法（gfx950 ISA） |
|---|---|---|
| CU 写、引擎读 | RS / gemm_a2a 的 staging 行 | system scope store（`global_store … sc0 sc1`，不留在 L2），`s_waitcnt vmcnt(0)` 后 system scope 原子加 counter（`global_atomic_add_x2 … sc1`），引擎 `POLL >=` counter |
| 引擎写、CU 读 | flag；RS 收到的 partial | system scope load（`global_load_dwordx2 … sc0 sc1`） |
| 引擎写、CU 读 | AG / a2a 的 bank 行 | mainloop 的普通 buffer load（经 L2），只在 flag 之后读，且一个 K step 不跨 piece：AG 的 piece 是整 256 行，a2a 的段宽 K 必须是 64 的倍数（host 检查）。同一个 bank 隔一次调用复用，靠 kernel 边界的 cache 维护 |

证伪：bank 填 NaN 并读回（让这些行留在 cache 里）、每次调用用新的操作数、背靠背调用不 sync，R = 2 / 3 / 4 全过。反证：让 AG tile 不等 flag，4 卡套件 137 项失败（读到 NaN，或者上一次调用的数据），说明这套测试能发现过早或过期的 bank 读。

### GEMM tile

- HipKittens CDNA4 的 bf16 GEMM（上游 @aa66af16 的 `kernels/cdna4/epilogue_fusion/gemm_base.cuh`），头文件原样拷贝在 `zero/csrc/hipkittens/cdna4`（prompt 写的是 `zero/csrc/hipkittens_cdna4/`；放在 cdna5 旁边是为了共用同一份 LICENSE 和 pre-commit / license 检查的排除规则，内容和上游 `include/cdna4` 逐文件相同）。
- 256×256×64，8 个 wave（2×4），两级 LDS stage，每级 4 个 128×64 半块，buffer load 直接写 LDS（`raw_buffer_load_lds`），MFMA 16×16×32；214 VGPR（a2a 256），无溢出，LDS 135168 B（一个 CU 一个 workgroup）。
- 和上游的不同：
  1. 操作数走 Zero* 的 Operand（`at(k)`、`cols(k, K)`、`wait(k)`、`b_for`）：每个 K step 的每个半块从 `op.at(k)` 建 buffer resource，长度是剩下的行，M / N tail 读 0；我们的 A 在加载前 `op.wait(k)`（a2a 的段）。
  2. K 是 8 的倍数即可：K 不是 128 的倍数时用带掩码的第二个 kernel（越过 K 的 8 列组的 voffset 指到 buffer 外读 0，奇数个 step 补一个全 0 的 step）；K 是 128 的倍数时用不带掩码的 kernel，和上游的循环一样快。
  3. 和 gfx1250 一样转置（kernel A = 我们的 B），一个 lane 持有 C 一行里 4 个连续列；C 以 bf16 暂存进 LDS（行补到 264），由共用的 epilogue 写出。
  4. LDS 地址作为 intrinsic 的指针传进去（intrinsic 据此设 M0）；在调用前手写的 M0 会被覆盖，因为 LDS 的空指针是 -1，不是 0。
  5. workgroup 顺序用 Schedule 的，再按 XCD 重编号（`chiplet_transform_chunked`）：plain GEMM 一组 64 个 tile；collective 的 schedule 一组 32 个（8 × 32 = 256，正好一整卡，到达顺序按整卡保持）。
  6. C 用 non-temporal store（`kNtStoreC`，和 hipBLASLt 的 `NTD4` 一样；gfx1250 为 false）。
- 单卡（`bench_zero_gemm_tile.py --tp 4`，20 个 shape）：hip / hipBLASLt 的 geomean 1.000（单个 shape 0.949–1.047）。上游原样的循环 1.010，加 XCD 重编号 1.006，加 non-temporal C 1.000。hipBLASLt 在这些 shape 上用 persistent stream-K kernel（256 个 WG）和按 shape 选的 tile（192×256、256×224、224×384）；我们一个 tile 一个 WG，最慢的是 N = 1536（1.045，tile 量化）。

### 测试（MI355X，`HSA_ENABLE_SDMA=0`）

- 单卡：`test_zero_gemm_gfx1250.py` 39 passed（gfx950 的 tile 参数），`test_zero_collective_poster.py` 16 passed（偶数引擎，含 `POLL >=`）。
- 多卡 ag / rs（`test_zero_collective_gemm_gfx1250.py --backend hip`）：两个 rank 共用一张卡、4 卡 `--quick`、4 / 3 / 2 卡 full 全过；pytest（一张卡、2 / 4 / 8 卡，加 GEMM、poster、push）63 passed。`flydsl` / `mixed` 后端是 gfx1250 的，gfx950 只跑 `hip`。
- 多卡 a2a（`test_zero_a2a_gemm_gfx1250.py`，两个算子，每次调用前 poison bank，再加背靠背）：4 / 3 / 2 卡全过，最大相对误差约 0.003。8 卡时 plan 1（`chunks = R - 1 = 7`，只有 6 个 row block）被参数检查拒绝，是测试 shape 的限制，不是架构问题。
- push 本身（`test_zero_collective_push.py`，不带 GEMM）：2 / 3 / 4 / 8 卡全过。

### 性能基线（4 × MI355X）

所有时间是 µs，launch 排在 GPU sleep 之后，取中位数，再取各 rank 的最大值。`serial` 是 RCCL 集合通信加 hipBLASLt，`fgemm` / `fcomm` 是 `parts="gemm"` / `parts="comm"`。Zero* 进程设 `HSA_ENABLE_SDMA=0`；CU 版本按它们自己的环境跑（不设）。

AG + GEMM（`benchmark/ops/training/bench_ag_gemm_gfx1250.py --op zero_hip --breakdown`，TP4）：

| layer | seq | M | N | K | gemm | ag | serial | fused | serial / fused | fgemm | fcomm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b qkv | 16384 | 4096 | 2560 | 8192 | 499.9 | 1268.7 | 1771.2 | 1445.6 | 1.225 | 521.0 | 1118.6 |
| llama3-70b qkv | 32768 | 8192 | 2560 | 8192 | 936.1 | 2485.7 | 3452.5 | 2591.2 | 1.332 | 952.2 | 2213.7 |
| llama3-70b gate_up | 16384 | 4096 | 14336 | 8192 | 2657.6 | 1267.9 | 4072.4 | 2671.8 | 1.524 | 2649.3 | 1117.9 |
| llama3-70b gate_up | 32768 | 8192 | 14336 | 8192 | 5305.8 | 2484.9 | 8373.8 | 5352.2 | 1.565 | 5291.9 | 2213.6 |
| llama3-8b qkv | 16384 | 4096 | 1536 | 4096 | 156.6 | 649.8 | 803.4 | 655.2 | 1.226 | 165.3 | 570.0 |
| llama3-8b qkv | 32768 | 8192 | 1536 | 4096 | 292.9 | 1267.3 | 1565.7 | 1293.2 | 1.211 | 294.7 | 1117.0 |
| llama3-8b gate_up | 16384 | 4096 | 7168 | 4096 | 722.7 | 649.1 | 1395.1 | 865.6 | 1.612 | 676.3 | 570.1 |
| llama3-8b gate_up | 32768 | 8192 | 7168 | 4096 | 1412.4 | 1267.6 | 2735.8 | 1686.0 | 1.623 | 1353.4 | 1118.0 |
| qwen2.5-32b gate_up | 16384 | 4096 | 13824 | 5120 | 1750.2 | 806.2 | 2586.2 | 1669.6 | 1.549 | 1643.9 | 707.0 |
| qwen2.5-32b gate_up | 32768 | 8192 | 13824 | 5120 | 3321.2 | 1568.7 | 5186.4 | 3199.8 | 1.621 | 3184.3 | 1392.1 |
| **geomean** | | | | | 1060.3 | 1238.8 | 2587.0 | 1798.4 | 1.439 | 1049.6 | 1093.6 |

GEMM + RS（`bench_gemm_rs_gfx1250.py --op zero_hip --breakdown`，TP4）：

| layer | seq | M | N | K | gemm | rs | serial | fused | serial / fused | fgemm | fcomm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3-70b o_proj | 16384 | 4096 | 8192 | 2048 | 403.7 | 1363.6 | 1772.9 | 1388.0 | 1.277 | 576.3 | 1118.4 |
| llama3-70b o_proj | 32768 | 8192 | 8192 | 2048 | 867.0 | 2615.0 | 3514.4 | 2507.4 | 1.402 | 1105.7 | 2225.5 |
| llama3-70b down | 16384 | 4096 | 8192 | 7168 | 1320.9 | 1361.5 | 2681.6 | 1755.7 | 1.527 | 1482.1 | 1118.7 |
| llama3-70b down | 32768 | 8192 | 8192 | 7168 | 2670.4 | 2620.8 | 5493.1 | 2956.8 | 1.858 | 2856.2 | 2224.4 |
| llama3-8b o_proj | 16384 | 4096 | 4096 | 1024 | 115.6 | 692.7 | 821.4 | 711.3 | 1.155 | 163.4 | 570.8 |
| llama3-8b o_proj | 32768 | 8192 | 4096 | 1024 | 220.3 | 1365.9 | 1601.3 | 1302.1 | 1.230 | 389.8 | 1118.6 |
| llama3-8b down | 16384 | 4096 | 4096 | 3584 | 340.3 | 701.4 | 1046.7 | 815.5 | 1.284 | 424.2 | 570.3 |
| llama3-8b down | 32768 | 8192 | 4096 | 3584 | 675.2 | 1367.4 | 2058.7 | 1430.8 | 1.439 | 831.7 | 1129.2 |
| qwen2.5-32b down | 16384 | 4096 | 5120 | 6912 | 793.7 | 877.9 | 1681.3 | 1128.2 | 1.490 | 870.4 | 707.2 |
| qwen2.5-32b down | 32768 | 8192 | 5120 | 6912 | 1598.5 | 1679.5 | 3261.6 | 1830.1 | 1.782 | 1742.9 | 1402.5 |
| **geomean** | | | | | 625.5 | 1327.7 | 2067.4 | 1447.3 | 1.429 | 787.7 | 1097.1 |

a2a + GEMM（`bench_a2a_gemm_gfx1250.py --op a2a_gemm`，Ulysses 4，seq 32768，fwd o_proj；CU 列是 `bench_a2a_gemm.py` 的 `fwd o_proj (+res)`，它还加 residual 并保留 gather 后的 O）：

| model | N | K | gemm | a2a | serial | zero | serial / zero | fgemm | fcomm | CU fused | zero / CU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 4096 | 4096 | 198.0 | 371.7 | 631.4 | 352.5 | 1.791 | 227.9 | 314.6 | 385.4 | 0.915 |
| llama3.1-70b | 8192 | 8192 | 752.6 | 702.5 | 1589.3 | 1059.0 | 1.501 | 879.9 | 599.3 | 1094.7 | 0.967 |
| qwen3-30b-a3b | 2048 | 4096 | 101.5 | 370.8 | 533.6 | 416.9 | 1.280 | 116.5 | 324.4 | 374.7 | 1.113 |
| qwen3-235b-a22b | 4096 | 8192 | 380.3 | 702.3 | 1208.0 | 759.6 | 1.590 | 441.4 | 601.1 | 732.0 | 1.038 |
| glm-4.7 | 5120 | 12288 | 725.1 | 1039.1 | 1961.2 | 1291.7 | 1.518 | 962.6 | 874.3 | 1243.2 | 1.039 |
| minimax-m2.5 | 3072 | 6144 | 226.6 | 536.7 | 858.1 | 581.5 | 1.476 | 311.3 | 465.7 | 555.4 | 1.047 |
| deepseek-v3 | 7168 | 16384 | 1324.9 | 1377.1 | 2994.9 | 2076.5 | 1.442 | 1772.8 | 1148.3 | 1852.0 | 1.121 |
| **geomean** | | | 384.9 | 655.9 | 1183.9 | 785.4 | 1.507 | 475.3 | 559.6 | 761.1 | 1.032 |

GEMM + a2a（`bench_a2a_gemm_gfx1250.py --op gemm_a2a`，fwd QKV；CU 列是 `bench_gemm_a2a.py` 的 `fwd QKV`）：

| model | N | K | gemm | a2a | serial | zero | serial / zero | fgemm | fcomm | CU fused | zero / CU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| llama3.1-8b | 6144 | 4096 | 292.2 | 537.9 | 919.1 | 775.3 | 1.185 | 306.6 | 599.1 | 590.0 | 1.314 |
| llama3.1-70b | 10240 | 8192 | 988.7 | 869.9 | 2079.2 | 1362.0 | 1.527 | 972.9 | 971.6 | 1222.0 | 1.115 |
| qwen3-30b-a3b | 5120 | 2048 | 142.7 | 454.2 | 670.1 | 595.8 | 1.125 | 155.0 | 506.0 | 428.8 | 1.389 |
| qwen3-235b-a22b | 9216 | 4096 | 441.3 | 786.6 | 1361.9 | 1100.1 | 1.238 | 470.2 | 878.2 | 796.4 | 1.381 |
| glm-4.7 | 14336 | 5120 | 910.4 | 1205.7 | 2323.3 | 1765.0 | 1.316 | 884.1 | 1342.3 | 1256.4 | 1.405 |
| minimax-m2.5 | 8192 | 3072 | 295.0 | 706.9 | 1115.2 | 1002.4 | 1.113 | 316.8 | 784.2 | 718.6 | 1.395 |
| **geomean** | | | 411.9 | 722.7 | 1285.8 | 1034.3 | 1.243 | 427.3 | 805.1 | 778.3 | 1.329 |

MLA 的 shape（`zero/benchmark/bench_zero_mla_shapes.py`，seq 32768，Ulysses 4）：CU 版本一个 launch 做 q 和 kv 两个投影（gather 一次 `[q_latent | c_kv | k_pe]`），Zero* 是两个 op 背靠背（`pair`）：

| model | 方向 | Zero* 两个 op | CU fused | Zero* / CU | 非融合（CU bench 的 unfused） |
|---|---|---|---|---|---|
| deepseek-v3 | AG（q K=1536 N=6144，kv K=512 N=8192） | 969.4 | 897.5 | 1.080 | 1949.5 |
| kimi-k2 | AG（N=3072 / 4096） | 769.6 | 721.0 | 1.067 | 1297.9 |
| deepseek-v3 | RS（dq N=1536 K=6144，dkv N=512 K=8192） | 1107.8 | 947.0 | 1.170 | 2139.6 |
| kimi-k2 | RS（K=3072 / 4096） | 901.9 | 743.5 | 1.213 | 1401.9 |

结论（优化轮之前）：

- 四个算子都比串行的 RCCL + hipBLASLt 快：AG 1.44×、RS 1.43×、a2a_gemm 1.51×、gemm_a2a 1.24×（geomean）。SDMA 的 all-gather / reduce-scatter 单独就比 RCCL 快 12% / 17%。
- 和 gfx950 的 CU 版本比：a2a_gemm 慢 3%（0.92–1.12，CU 版还多做 residual），gemm_a2a 慢 33%，MLA 的 AG / RS 两个 op 合起来比 CU 的一个 launch 慢 7–8% / 17–21%。
- 最大的差距在 gemm_a2a：它的通信单独就比 RCCL a2a 慢 11%，fused 比 max(fgemm, fcomm) 高 28%。其次是 RS 的 GEMM 部分比 hipBLASLt 慢 26%（peer tile 用 system scope store 写 staging），以及 AG / RS 的 fused 比 max(fgemm, fcomm) 高 13% / 20%。
- gfx1250 的参照（同样 10 个 shape 的 geomean）：AG fused 679、RS fused 529；gfx950 是 1798、1447。

### 共享文件改动（gfx1250 需要回归）

在 MI355X 上按 gfx1250 编译、和 a084b100 逐条比较 ISA：GEMM 的 6 个 kernel、poster 的 2 个、ZeroEP 的 15 个完全一样，所以设备代码没变。下面的改动在 gfx950 机器上没法跑 gfx1250 验证，需要有 gfx1250 的人回归（单卡 `test_zero_gemm_gfx1250.py`、poster，4 卡 `test_zero_collective_gemm_gfx1250.py` 三个后端、`test_zero_a2a_gemm_gfx1250.py`、`test_zero_collective_push.py`）：

| 文件 | 改动 | 对 gfx1250 |
|---|---|---|
| `setup.py`、`zero/build.sh` | 按 `GPU_ARCHS` 选架构，`*_gfx1250.cu` 只在 gfx1250 编 | 默认仍是 gfx1250 |
| `sdma/arch.cuh`、`sdma/gfx1250/{arch,packets}.cuh` | 新的架构层（取自 ZeroEP），包编码从 `sdma_queue.cuh` 挪过来 | ISA 相同 |
| `sdma/sdma_queue.cuh` | ZeroEP 版（按引擎列表建 pool、`kfd_node_of`、`link_engine`、`num_engines`），保留 `queue_pool(owner, device, num_queues, ring_bytes, first_engine)` | queue 仍在 `(first + i) % 16` |
| `collective/zero_collective_gfx1250.cu` → `zero_collective.cu` | 共用；`kMaxCopyBytes` 取架构常量（gfx1250 64 MiB，不变），doorbell 前的序用 `release_to_engines()`；`Poster` 可以按引擎列表建 | ISA 相同 |
| `collective/zero_collective.h`、`pytorch/zero_collective.{hpp,cpp}`、`pytorch/bindings.cpp` | 新增 `arch`、`max_copy_bytes`、`kfd_node`、`link_engine`、`num_engines`、`Poster(owner, engines)`；ZeroEP 子模块只在 gfx1250 绑定 | 旧接口不变 |
| `collective/zero_gemm_gfx1250.cu` → 加 `zero_gemm_launch.cuh` | 形状检查和 launcher 挪到共用头文件 | ISA 相同 |
| `gemm/tile_config.cuh` → `operand.cuh` + `tile_config_gfx1250.cuh` | 拆成共用的 Operand 和 gfx1250 的 TileConfig（加 `kNtStoreC = false`） | ISA 相同 |
| `gemm/epilogue_gfx1250.cuh` → `epilogue.cuh` | 共用；`store_chunk` 加 `kNt` 模板参数（默认 false） | ISA 相同 |
| `gemm/kernel_gfx1250.cuh`、`mainloop_gfx1250.cuh`、`schedule.cuh` | `launch_tiles`、include 路径 | ISA 相同 |
| `primus_turbo/zero/collective_gemm.py` | `DEFAULT_NUM_QUEUES = None`（gfx1250 解析为 8），`MAX_COPY_BYTES` 改为 `_max_copy_bytes()`（gfx1250 仍 64 MiB），gfx950 才收集 KFD node 和选链路引擎；`zero_a2a_gemm` 在 R = 1 时不 stagger | 行为不变（R = 1 的 stagger 以前会除零） |
| 测试 | poster / gemm / collective 测试在 gfx950 也跑；a2a 测试每次调用前 poison bank；新增 push 测试 | a2a 测试多了 poison |
