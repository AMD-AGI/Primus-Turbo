# Prompt: 4×MI455X 上验证 ZeroEP 共享槽池（方案 B）

把下面整段发给在 **4 卡 MI455X 机器**上的 agent。目标：确认 ZeroEP 改成共享槽池之后，单测全绿；性能与 a29349d6（#769）持平；Primus DeepSeek-V3 proxy 的 loss、单步时间不变，ZeroEP 显存明显下降；PP2×EP2 能跑通。

---

你在一台 **4 × MI455X（gfx1250）** 机器上。请验证 Primus-Turbo 里 ZeroEP 的一次改动（"共享槽池"），并和改动前的提交 `a29349d6`（PR #769）对比。只做验证和必要的小修，不要重新设计。

## 背景（只读）

ZeroEP 用 SDMA 引擎做 MoE 的 dispatch / combine，数据直接写进 grouped GEMM 的输入。

- **改动前（a29349d6）**：每个 `ZeroEPDispatcher`（每层一个）按最坏情况分配两份接收区（奇偶各一份）。最坏情况的行数是 `world × max_tokens × min(topk, E/world)`。同时只能有一个 dispatch 在途，不支持 PP。
- **改动后**：同一 EP 组、同一 shape 的所有层共用一个 `ZeroEPPool`。
  - 每个 dispatch 占一个 payload 槽，直到它的反向结束才释放。槽的容量默认是平均每 rank 行数的 1.5 倍，即 `1.5 × max_tokens × topk`。
  - 槽不够时，所有 rank 一起每次扩 4 个槽。
  - 某个 rank 收不下时整组都不发数据，输出和梯度全 0。训练循环在 `optimizer.step` 之前调用 `zero_ep_overflow_check()`（一次 all-reduce），溢出就跳过这一步并调用 `zero_ep_grow_capacity()`。
  - 还修了两个 bug：超过 4 个 rank 时，接收端没等 rank 4–7 的数据到达；replay 的源梯度可能在 SDMA 读完之前被分配器重用。

基线（#769，4×MI455X，EP4，bf16）：

- DeepSeek-V3 proxy shape（8192 tok，hidden 7168，128 experts，top-8）前向：dispatch 338 µs，combine 286 µs。
- Primus DSV3 proxy（4 层，EP4）：893.0 ms/step，loss 与 DeepEP 一致。
- 改动前 ZeroEP 每层的显存：两份接收区约 7.5 GB，加 combine 缓冲约 1.9 GB，即每层约 9.4 GB，4 层约 38 GB。
- 改动后的预期：一个池。4 层前向各占 1 个槽，反向再加 1 个 replay，共需 5 个槽，按 4 个一块实际分配 8 个。每个槽约 1.4 GB，合计约 11 GB，再加约 1.9 GB 的 combine 缓冲，共约 13 GB。

## 代码

改动在分支 `feat/zero-collective-gemm-gfx1250` 上，本次改动是其中的提交 `470dd439`（"ZeroEP: receive slots shared by every layer (ZeroEPPool) ..."）。之后 Zero* 系列整体搬进了仓库顶层的 `zero/`：C++ 在 `zero/csrc`，测试在 `zero/tests`，bench 在 `zero/benchmark`，这份 prompt 在 `zero/docs/ep-slot-pool/`；Python 在 `primus_turbo.zero`（ZeroEP 的 op 是 `primus_turbo.zero.ep`，旧路径 `primus_turbo.pytorch.ops.moe.zero_ep_dispatch` 和 `primus_turbo.pytorch.modules.ZeroEPTokenDispatcher` 已删掉，没有兼容层）。ZeroEP 编进独立扩展 `primus_turbo.zero._C`，不再用 `-fgpu-rdc`，所以性能也要和 470dd439 再对一次。下面的命令用的是新路径；在 470dd439 上跑时换回旧路径。

分支如果已经推到 GitHub，直接 `git fetch origin feat/zero-collective-gemm-gfx1250`；否则用 `zero/docs/ep-slot-pool/` 下的文件：

- `zero_ep_slot_pool.bundle`：git bundle，内容是 `origin/main..feat/zero-collective-gemm-gfx1250`，需要先 fetch 过 origin/main（`fb5bd77a` 或更新）。
- `bench_zero_ep_roundtrip_compat.py`：同一份脚本，在新旧两个 API 上都能跑（新旧 import 路径都会试），用来测 dispatch / combine / fwd+bwd 的时间和 ZeroEP 占用的显存。
- `zero_ep_overflow_patches.py`：Primus 的 patch，在 `optimizer.step` 之前做溢出检查、跳步和扩容。

```bash
git clone git@github.com:AMD-AGI/Primus-Turbo.git Turbo-slot && cd Turbo-slot   # 或用已有的 clone，先 git fetch origin
git fetch <路径>/zero_ep_slot_pool.bundle feat/zero-collective-gemm-gfx1250:zero-ep-slot-pool
git checkout zero-ep-slot-pool && git submodule update --init --recursive
git log --oneline -3   # 应能看到 470dd439
```

单卡机器上已经跑过：两个测试文件在 1 个 rank、2 个和 4 个 rank 共用 GPU 0 时都通过。8 个 rank 共用一张卡会因 SDMA 队列不够而失败（`hsaKmtCreateQueueExt` error 6），这是共卡的资源限制，不是协议问题。

对照组用 `a29349d6`。如果 #769 当时的构建还在，直接用；否则 `git worktree add ../Turbo-a29349d6 a29349d6`，单独构建。

## 硬性要求

1. 用镜像 `amdprimus/amdprimus:tas-20261201`，在容器里构建和运行，容器要能看见全部 4 张卡。
2. 所有 ZeroEP 进程都设 `HSA_ENABLE_SDMA=0`。
3. 机器上有 `gpulock` 就让所有 GPU 作业经过它，并把 `timeout` 放在 docker 里面；没有就直接跑，跑前用 `amd-smi` 确认卡是空闲的。不要动别人的进程。
4. 新旧对比必须用相同的 shape、相同的 `--queues`、相同的容器，在同一时段跑。
5. 改动 Turbo 代码只限于修 bug。每处改动写清原因，并把 diff 一起交回。

## 步骤

### 1. 构建

```bash
MAX_JOBS=64 GPU_ARCHS=gfx1250 python3 setup.py build_ext --inplace   # 也编 primus_turbo.zero._C
# 之后只改了 zero/csrc：zero/build.sh 只重编 Zero 扩展
```

### 2. 单测

```bash
HSA_ENABLE_SDMA=0 python3 -m pytest -v -p no:cacheprovider \
  zero/tests/test_zero_ep_dispatch.py zero/tests/test_zero_ep_token_dispatcher.py
```

这会依次在 1 个 rank、2 个 rank 共用 GPU 0、2 卡、4 卡上跑 torchrun 套件。也可以单独跑 4 卡：

```bash
HSA_ENABLE_SDMA=0 python3 -m torch.distributed.run --nproc_per_node 4 zero/tests/test_zero_ep_dispatch.py
HSA_ENABLE_SDMA=0 python3 -m torch.distributed.run --nproc_per_node 4 zero/tests/test_zero_ep_token_dispatcher.py
```

期望输出分别是 `zero ep dispatch: all cases passed (n=4)` 和 `zero ep token dispatcher: all cases passed (n=4)`。

如果卡住：ZeroEP 的 kernel 会一直自旋等对端。先看是哪一个 check（失败信息里带了 tag），再看是否有 rank 先抛了 Python 异常（那样其他 rank 会一直等）。

### 3. 性能（新旧对比，各跑 2 轮）

```bash
# 两棵树各跑一次，PYTHONPATH 指向对应的树
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 <路径>/bench_zero_ep_roundtrip_compat.py --tokens 4096 8192
HSA_ENABLE_SDMA=0 torchrun --nproc-per-node 4 zero/benchmark/bench_zero_ep_dispatch.py \
  --tokens 4096 8192 --experts 128 --skip deepep rccl
```

通过标准：

- compat 脚本的 dispatch / combine / fwd+bwd 三项，新旧差在 ±3% 以内。
- 仓库 bench 里 `dispatch serial`、`dispatch pipelined`、`dispatch+gemm (exact M)`、`(cap 1.1x)` 几行，新旧差在 ±3% 以内。
- 新代码 8192 tok 时的 dispatch / combine 应接近 338 / 286 µs。
- `whole buffer`（旧，最坏情况）和 `whole slot`（新，1.5 倍）的含义不同，不参与比较。
- compat 脚本报告的 `memory` 应该明显下降。

### 4. Primus DSV3 proxy（4 层，EP4）

1. 用 #769 时同一份配置（`use_turbo_zero_ep`），同样的步数和数据。
2. 把 `zero_ep_overflow_patches.py` 拷到 Primus 的 `primus/backends/megatron/patches/turbo/` 下，那里的模块会被自动发现。
3. Primus 里 import `ZeroEPTokenDispatcher` 的地方改成 `from primus_turbo.zero import ZeroEPTokenDispatcher`（旧路径已删）。再看 Primus 构造 `ZeroEPTokenDispatcher` 时传了哪些参数。新签名是 `(num_experts, router_topk, ep_group, hidden_size, max_tokens, num_queues=16, recv_rows=None, overflow_check_interval=0, capacity_factor=1.5)`。
   - 如果它传了 `overflow_check_interval`，改成 0（或者干脆不传），让溢出走跳步的路径。
   - 如果它传了 `recv_rows`，去掉，让默认的 1.5 倍生效。
4. 记录新旧两边的 loss 曲线、稳态单步时间，以及显存。
   - ZeroEP 的缓冲是直接用 `hipMalloc` 分配的，不在 PyTorch 分配器的统计里。所以除了 Megatron 报的 max allocated，还要在稳态时用 `amd-smi metric --mem-usage`（或在进程里调 `torch.cuda.mem_get_info()`）记录整卡显存用量。
5. 通过标准：
   - loss 与改动前逐步一致（同种子时应完全一致；不一致就给出前几步的差）。
   - 单步时间在 893.0 ms ±1% 内。
   - 整卡显存比改动前少约 25 GB（预期从每层约 9.4 GB 的固定占用，变成一个池共约 13 GB）。
   - 日志里不应该出现 `zero_ep_overflow_guard ... step skipped`；如果出现，记下第几步、扩容后的 capacity。

### 5. PP2×EP2

同一份 proxy 配置，改成 `pipeline_model_parallel_size=2`、`expert_model_parallel_size=2`，num microbatches ≥ 4（1F1B 会让多个 microbatch 的 dispatch 同时在途）。

通过标准：跑完所有步，没有卡死；loss 与 PP1×EP4 的走势一致（并行方式不同，不要求逐位一致）；记录单步时间和整卡显存。

## 产出

1. 环境摘要：主机、镜像、ROCm / torch 版本、两棵树的 commit。
2. 单测结果：每个入口通过或失败；失败的话给出 tag 和日志。
3. 性能表：compat 脚本和仓库 bench，新旧各 2 轮，以及差值百分比。
4. Primus proxy 表：loss（前 10 步加最后 1 步）、单步时间、Megatron max allocated、整卡显存，新旧对比。
5. PP2×EP2：是否跑通、单步时间、显存、loss 走势。
6. 一句结论：能不能合入；不能的话，卡在哪一项。
7. 如果修了 Turbo 代码，附上 diff 和原因。

## 不要做的事

- 不要改 kernel 的协议（代际号、门控、溢出语义），除非是确定的 bug，并写明复现方法。
- 不要为了对比而改 bench 的计时方式。
- 不要提交或推送任何东西，除非用户明确要求。

开始执行。
