# Prompt：在 MI455X 上验证 Zero* collective GEMM 的 HIP 版

把下面整段发给在 **MI455X（gfx1250）机器**上的 agent。最好是 4 卡机；单卡机只能做前两步。目标：HIP 版的 Zero* GEMM（tile 本身、ZeroAG + GEMM、GEMM + ZeroRS）在单卡、两 rank 共卡、4 卡上结果都正确，并记录第一版的性能基线，和 FlyDSL 版对照。

---

你在一台 **MI455X（gfx1250）** 机器上。请验证 Primus-Turbo 里 Zero* collective GEMM 的 HIP 实现。这批代码**只编译过，从没在 GPU 上跑过**，所以先从单卡最小用例开始，一层层往上。只做验证和必要的小修，不要重新设计。

## 背景（只读）

- Zero* 系列（ZeroEP 和 Zero* collective GEMM）都在仓库顶层的 `zero/` 下：C++ 在 `zero/csrc`，测试在 `zero/tests`，bench 在 `zero/benchmark`，文档在 `zero/docs`；Python 在 `primus_turbo/zero/`。它们编进独立扩展 `primus_turbo.zero._C`，`zero/build.sh` 可以只重编这个扩展。
- `zero_ag_gemm`：`all_gather(a) @ b.T`；`zero_gemm_rs`：`reduce_scatter(a @ b.T)`。集合通信由 GPU 自己往 SDMA 用户态队列下发（`zero/csrc/collective` 的 post / join kernel），GEMM 的 tile 等 flag（AG）或者给 counter 计数、再等 peer 的 partial（RS）。
- GEMM 是新的分层 HIP tile 框架（从 HipKittens gfx1250 GEMM 移植）：`zero/csrc/gemm/`，设计见 `zero/docs/collective-hip/DESIGN.md`。默认 tile 256×256×32、4×2 个 wave；另有 64×64×32、2×2 的调试 tile。
- Python 入口 `primus_turbo/zero/collective_gemm.py`（不依赖 FlyDSL）。FlyDSL 版 `primus_turbo/flydsl/fused_collective_gemm/gfx1250/zero_collective_gemm.py` 保留作对照，两者共用同一个 workspace、pusher 和 epoch。
- 这次还修了 `ZeroPusher` 的一个潜在死锁：同一个 group 上 RS 的 `chunks` 前后不同时，旧代码的 counter 目标值会对不上，SDMA POLL 永远等不到。现在每种 `chunks` 一组独立 counter。FlyDSL 版也用这个 pusher，所以它的行为也变了。
- 编译时的资源使用（无溢出）：256 tile 325–330 VGPR、100352 B LDS；64 tile 71–82 VGPR、74240 B LDS。

## 代码

分支 `feat/zero-collective-gemm-gfx1250`。写这份 prompt 时改动还在工作区、没有提交；提交后把 commit 填在这里：`<commit>`。

```bash
cd Turbo && git fetch origin && git checkout feat/zero-collective-gemm-gfx1250 && git submodule update --init --recursive
git log --oneline -3
```

## 硬性要求

1. 在容器里构建和运行（镜像 `amdprimus/amdprimus:tas-20261201` 或当前开发容器），容器要能看见要用的卡。
2. 所有 Zero* 进程都设 `HSA_ENABLE_SDMA=0`。
3. 机器上有 `gpulock` 就让所有 GPU 作业经过它，并把 `timeout` 放在 docker 里面；没有就直接跑，跑前用 `amd-smi` 确认卡是空闲的。不要动别人的进程，也不要改 gpulock 仓库。
4. 改 Turbo 代码只限于修 bug。每处改动写清原因，把 diff 一起交回。
5. 每一步失败就停下来定位，不要跳到下一步。

## 步骤

### 1. 构建

```bash
# 第一次：全量构建，也会编 primus_turbo.zero._C
MAX_JOBS=64 GPU_ARCHS=gfx1250 python3 setup.py build_ext --inplace
python3 -c "import primus_turbo.zero._C.collective as z; print(z.gemm_tiles())"
# 期望：[[256, 256, 32, 4, 2], [64, 64, 32, 2, 2]]
```

之后只改了 `zero/csrc` 的话，用 `zero/build.sh` 重编，它只编 Zero 扩展，并且只重编改过的文件。

### 2. 单卡：tile 本身和单卡模拟的 AG / RS

```bash
export HSA_ENABLE_SDMA=0
# 先跑最小的用例，再跑全部
pytest -x -q "zero/tests/test_zero_gemm_gfx1250.py::test_gemm[256-256-32-64x64]"
pytest -x -q zero/tests/test_zero_gemm_gfx1250.py
pytest -x -q zero/tests/test_zero_collective_poster.py
# ZeroEP 也搬进了这个扩展（不再用 -fgpu-rdc 编），顺带回归一次
pytest -x -q zero/tests/test_zero_ep_dispatch.py zero/tests/test_zero_ep_token_dispatcher.py
```

`test_zero_gemm_gfx1250.py` 的后半部分不需要第二张卡：它手工填好 bank、预先把 flag 置到 epoch，直接调 `primus_turbo.zero._C.collective.ag_gemm / gemm_rs`，检查 AG 的 peer 行寻址、RS 的 staging slot、partial 相加和 counter 计数（R 最多 8）。

**失败时的排查顺序**：

1. **所有 GEMM 都错**：先看 TDM 描述符（`gemm/hk_prims_gfx1250.cuh` 的 `tdm_load_slab`：stride 单位是元素，pad interval 编码是 `log2(dwords) - 1`，word 0 = `0x7510000`），再看 `load_operand` 的 lane 布局，最后看 `for_each_pair` 的行列映射。把 64 tile、M = N = 64、K = 32 的输出和参考打出来，看错的模式：按行错、按列错，还是只在 16×16 块内部错。
2. **只在 N tail 错**（N = 1000、130、2）：看 epilogue 的列遮罩，以及 B 超出 N 的行 TDM 是否读成 0 或其他值（这些列本来就被遮掉，只要不 fault 就行）。
3. **只在长 K 或多个 K 步时错**：看 mainloop 的 `wait_tensorcnt` / `wg_sync` 和 stage 轮转。
4. **launch 挂住**：`sys_sync.cuh` 的 `spin_until_ge` 大约每 10 s 打印一次 `flag wait timeout`。单卡测试里所有 flag 都预先置好了，正常不会等。
5. **AG / RS 单卡测试错，但 plain GEMM 对**：看 `schedule.cuh` 的 tile 顺序和行地址，以及 `AddPartialsEpilogue` 的 bank 行号 `src * M + row`。

### 3. 两个 rank 共用一张卡

```bash
for be in hip flydsl mixed; do
  torchrun --nproc_per_node 2 zero/tests/test_zero_collective_gemm_gfx1250.py --share-gpu --backend $be
done
```

`mixed` 在同一个 group 上交替用两个后端，验证它们共享 workspace 和 epoch。用例里有一条 RS 先 `chunks=1` 再 `chunks=2` 的序列，专门覆盖上面修的 counter 死锁。

### 4. 4 卡（单卡机跳过）

```bash
for be in hip flydsl mixed; do
  torchrun --nproc_per_node 4 zero/tests/test_zero_collective_gemm_gfx1250.py --quick --backend $be
  torchrun --nproc_per_node 4 zero/tests/test_zero_collective_gemm_gfx1250.py --backend $be
done
# 有 8 卡也跑 --nproc_per_node 8
```

### 5. 性能基线（只记录，不设门槛）

```bash
# 单卡：HIP tile vs hipBLASLt vs FlyDSL grouped NT，shape 是 AG / RS bench 在 TP4 下的 GEMM
python3 zero/benchmark/bench_zero_gemm_tile.py --tp 4 --json | tee zero_gemm_tile_tp4.txt
python3 zero/benchmark/bench_zero_gemm_tile.py --tp 4 --tile 64 64 32 2 2 --layers "llama3-8b" | tee zero_gemm_tile_tp4_t64.txt

# 4 卡：同一时段、同一容器，三个 op 对比
for op in sdma zero zero_hip; do
  torchrun --nproc_per_node 4 benchmark/ops/training/bench_ag_gemm_gfx1250.py --op $op --breakdown --json | tee ag_$op.txt
  torchrun --nproc_per_node 4 benchmark/ops/training/bench_gemm_rs_gfx1250.py --op $op --breakdown --json | tee rs_$op.txt
done
```

第一版 HIP tile 预计比 FlyDSL 慢：tile_k 是 32（FlyDSL 是 128），没有 split_bar、fragment ring、lds_cosched，epilogue 每 lane 只写 4 B。差距清单见 DESIGN.md。这一步只记录数字，不要开始优化。

## 交回

1. 每一步的命令和结果（通过 / 失败、失败的完整输出）。
2. 修过的 bug：原因和 diff。
3. 性能表：`bench_zero_gemm_tile.py` 的完整输出和 geomean；AG / RS 三个 op 的 `fused`、`fgemm`、`fcomm`、`speedup`。
4. 如果 FlyDSL 版的结果或时间相比改动前有变化（它现在用新的 pusher），单独列出来。
