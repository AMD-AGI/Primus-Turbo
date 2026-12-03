FSDP-style interference matrix on 4 x MI455X (ROCm 10.2.0a20261011 runtime, RCCL 2.32.3), default process group without device_id:
all_gather_into_tensor / reduce_scatter_tensor (64 MiB bf16 shard per rank, 8 back to back) on a side stream,
pinned H2D / D2H (256 MiB, 8 back to back) on a copy stream, bf16 GEMM 6144^3 (x4) on a compute stream.
Each scenario enqueues its components in the listed order (e.g. AG+H2D: the all-gathers first) with no shared
release event; rates are each component's bytes (NCCL busbw for AG/RS) or FLOPs over its own event span,
median of 10 iterations, rank 0; % is of the component alone.
  base.txt        16 scenarios (communication always enqueued before copies)
  nodda.txt       the same with RCCL_DDA_ENABLE=0 (no CE-Scratch: the all-gather runs as a kernel)
  cf.txt          solo + comm-first + copy-first (H2D+AG etc.: copies enqueued first)
  cf_nodda.txt    the same with RCCL_DDA_ENABLE=0
  algos.txt       NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=COLL: AllGather impl selected (ReduceScatter prints none: kernel path)
  copy_sweep_cMxN[_nodda].txt   solo + comm+copy with COPY_MB=M, INNER_COPY=N (default 256 x 8), all else default;
                                _nodda adds RCCL_DDA_ENABLE=0
  default/        the bench unmodified at its defaults, run 3 times (input of ../../fsdp-overlap-MI455X.html):
                    base_{1,2,3}   16 scenarios as shipped
                    nodda_{1,2,3}  the same with RCCL_DDA_ENABLE=0
                    cf_{1,2,3}     KINDS=solo,copy+comm with the four copy-first scenarios added (H2D+AG etc.)
                    path.txt / path_nodda.txt   rank-0 "impl selected" lines, KINDS=solo, default / RCCL_DDA_ENABLE=0
                  .json is the bench output, .txt its PROG lines
  ce/             the default bench plus the four copy-first scenarios, with a COMM_MODE switch (bench copy not kept
                  here): COMM_MODE=ce runs the all-gather on a communicator with NCCL_CTA_POLICY_ZERO whose buffers
                  are ncclMemAlloc memory registered as symmetric windows (RCCL "CE" path: hipMemcpyBatchAsync on
                  the copy engines, no scratch); the reduce-scatter stays on WORLD unless CE_COLLS=AG,RS.
                  A CHECK line verifies both collectives' results before timing. One job, alternating:
                    def_{1,2,3}  COMM_MODE=default (identical to the bench)
                    ce_{1,2,3}   COMM_MODE=ce (all-gather only)
                    ce_agrs      COMM_MODE=ce CE_COLLS=AG,RS (reduce-scatter falls to the SYM kernel)
                    path_ce.txt  rank-0 "impl selected" / CE lines, KINDS=solo, CE_COLLS=AG,RS
                    rs_force_ce.txt  the reduce-scatter on the CE communicator stays SYM (a CU kernel reading the peers'
                                 windows, 331 vs 918 GB/s default) with RCCL_FORCE_CE=1 too: RCCL 2.32 has no copy-engine
                                 reduce-scatter (no knob in 2.32.3 or 2.32.6; CE paths are all-gather, all-to-all, all-reduce)
  engine_env/     KINDS=solo,comm+copy,copy+comm,comm+comp, one run each, COMM_MODE default / ce, with no env or one of
                  HSA_ENABLE_SDMA_RECOMMENDED_ENG=0, HSA_ENABLE_SDMA_GANG=0, HSA_ENABLE_PEER_SDMA=0 (the ROCr knobs that
                  could move RCCL's peer copies off engine 0). None changes anything: copy-first AG stays 5-7%,
                  copies next to the all-gather 94-96%. HIP has no engine-selection knob (strings of libamdhip64).
  gemm/           the scenarios where the GEMM loses most (AG+GEMM, RS+GEMM and the three triples), image
                  amdprimus/amdprimus:tas-20261126 (torch 2.14 built for ROCm 10.2.0a20261011, the same HIP / RCCL
                  2.32.3 runtime as tas-20261201, whose torch is built for 10.3):
                    base_1126/        the bench unmodified, KINDS=solo,comm+comp,triple, 3 runs (same numbers as tas-20261201)
                    trace_kernels.txt rocprofv3 kernel summary (needs ROCPROF_TMPDIR off the container /tmp: its ring
                                      buffer mmap fails there with errno 22). GEMM: 576 workgroups x 266 KB LDS (one per
                                      CU); RCCL reduce-scatter: 256 CTAs x 84 KB LDS, so the two cannot share a CU and
                                      serialize; the CE-Scratch all-gather runs two 256-workgroup blit kernels per call.
                    screen/           one run per variant (variants.txt); bench copy switches, not kept here:
                                        AG_INPLACE=1   all-gather input is the rank's slice of its output (as FSDP2 does)
                                        COMM_MODE=ce   all-gather on the CTA_POLICY_ZERO communicator over registered windows
                                        RS_MODE=a2a    reduce-scatter as all_to_all_single on that communicator (copy engines)
                                                       plus torch.sum of the world received chunks on the comm stream
                                        DEBUG_CLR_LIMIT_BLIT_WG, NCCL_MAX_NCHANNELS as set
                    confirm/          the five kept variants, 3 runs alternating, KINDS=solo,comm+comp,triple,comm+copy,copy+comm;
                                      plot_fix.py -> fix_vs_default.png (def vs both, % of the def component alone)
  hsa_engine/     H2D / D2H moved off HIP onto an SDMA engine picked by hand (bench copy not kept here): COPY_PATH=hsa
                  issues each copy with hsa_amd_memory_async_copy_on_engine on engine COPY_ENGINE, chained on the
                  previous copy's signal, outside any HIP stream, and times the 8 copies from their host issue to the
                  last copy's DMA end (ROCr async-copy profiling; that end timestamp can land a moment after the signal
                  reaches 0, so it is polled), so time queued behind other work on the engine counts. A CHECK line
                  verifies one H2D and one D2H through that path. All scenarios, 3 runs alternating (variants.txt):
                    def      the bench unmodified
                    both     RS_MODE=a2a COMM_MODE=ce AG_INPLACE=1 (as gemm/confirm), copies via HIP
                    both_e3  both + copies on SDMA engine 3: copies 100% everywhere, copy-first all-gather / reduce-scatter
                             no longer wait behind the copies (7% -> 133-147% / 87-94% of the def solo), GEMM unchanged;
                             a collective takes 1-10% longer next to a copy that now really runs beside it, most with
                             H2D (AG+H2D 1.32 -> 1.45 ms, RS+H2D 1.82 -> 1.97 ms)
                    both_e0  both + copies on engine 0 through HSA: the same numbers as both (HIP puts the copies there)
                    def_e3   def + copies on engine 3
                  plot_e3.py -> engine3.png (def / both / both_e3, % of the def component alone)
  rs_split/       why the all-to-all reduce-scatter still costs the GEMM 12%: KINDS=solo,comm+comp, 3 runs alternating,
                  RS_MODE=a2a (all-to-all + sum), a2a_nosum (the all-to-all only), sum_only (the sum only; neither of the
                  last two is a valid reduce-scatter), all with COMM_MODE=ce AG_INPLACE=1, plus def. GEMM next to it:
                  def 49%, a2a 88%, a2a_nosum 91%, sum_only 90% (the all-gather beside the GEMM: 94-95%).
                    trace_kernels.txt  kernel trace of a2a: every call still runs CU kernels on the comm stream (4
                                       batchMemOp, one 256-workgroup copyBufferBatch, one 65536-workgroup sum), each
                                       1.3-12x slower next to the GEMM
  light_gemm/     is it the CUs? KINDS=solo,comm+comp,triple, 3 runs alternating, image amdprimus/amdprimus:tas-20261201
                  (Triton 3.9.0: the 1126 image's Triton faults on gfx1250; it loads the same librccl.so.1 as tas-20261126,
                  sha256 fe8acbb4..., ncclGetVersion 23203 = RCCL 2.32.3, although its torch reports 2.32.6, the
                  headers it was built against), SKIP_DESTROY=1. The bench copy
                  (not kept here) gained GEMM_KERNEL=p<G>w<W>: the GEMM on Primus-Turbo's Triton _bf16_persistent_gemm_kernel
                  (256x256x64 tiles, 2 stages, num_warps W: w8 = 2 x 248 VGPRs per SIMD, 136 KB LDS) with G workgroups,
                  so 256 - G CUs stay free; a CHECK gemm line verifies it. At 6144^3 G = 256 / 224 / 192 run at the same
                  1183-1219 TF (576 tiles take 3 rounds each way), 55-57% of hipBLASLt's 2152 TF, so they differ only in
                  free CUs. Variants (variants.txt): d_* default communication, f_* the both_e3 fixes; *_hbl hipBLASLt,
                  *_p256 / *_p224 / *_p192 the Triton GEMM on 256 / 224 / 192 CUs. Per-component % of the same variant's
                  solo: default all-gather next to the GEMM 62 / 78 / 89%, fixed reduce-scatter 58 / 64 / 69%, fixed
                  all-gather 97-98% on all three (79% next to hipBLASLt's 512-VGPR kernel: its 8-VGPR handshake kernel
                  fits beside 2 x 248 VGPRs, not beside 512), default reduce-scatter 55-58% (its 256 x 84 KB LDS kernel
                  needs more than 64 CUs). A Triton GEMM runs ~2x as long as hipBLASLt's, so compare comm % within the
                  Triton rows; .txt is the PROG / CHECK lines of each run. The GEMM itself next to the all-gather
                  (hbl / p256 / p224 / p192): d_* 91 / 91 / 90 / 89%, n_* 91 / 96 / 97 / 94%, f_* 95 / 97 / 99 / 96%:
                  free CUs do not help the GEMM, removing the all-gather's local copies does (fsdp-overlap-fix-MI455X.html
                  sections 2 and 5).
                  n_* (variants_noinp.txt): the fixes without AG_INPLACE, as fsdp-overlap-fix-MI455X.html recommends.
                  The all-gather then copies the rank's own chunk input -> output with a CU blit kernel, which cannot
                  sit beside the Triton GEMM on all 256 CUs: all-gather 57% there, 98% with 32 or 64 CUs free
                  (reduce-scatter as f_*: 58 / 64 / 70%)
  noinplace/      the fixes without the in-place all-gather (all scenarios, 3 runs alternating, tas-20261126, SKIP_DESTROY=1;
                  variants.txt): def (the bench), fix (RS_MODE=a2a COMM_MODE=ce COPY_PATH=hsa COPY_ENGINE=3: all-gather
                  input and output both registered windows), fix_icp (fix + NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1: no measurable
                  change), both_e3 (fix + AG_INPLACE=1, as hsa_engine/). Without in-place the all-gather solo takes
                  1.34 vs 1.31 ms and the GEMM next to it keeps 91-92% vs 95% of the def solo; copies 100% and the
                  reduce-scatter are unchanged. Input of ../../fsdp-overlap-fix-MI455X.html (def = before, fix = after)
  rs_copy/        why the fixed reduce-scatter keeps less next to a copy than the default one (96-99% -> 88-95% of the
                  def solo in noinplace/): KINDS=solo,comm+copy,copy+comm, 3 runs alternating, tas-20261126,
                  SKIP_DESTROY=1 (variants.txt): def, fix (as noinplace/), fix_hip (fix with the copies left on HIP,
                  i.e. engine 0 with the communication), nosum / sum (fix with RS_MODE=a2a_nosum / sum_only: just the
                  all-to-all or just the sum). Per reduce-scatter call alone: def 219 us, fix 224 us (all-to-all 165 +
                  sum 56). Next to H2D the all-to-all takes 21 us (+13%) longer, the whole of fix's +20 us, the sum
                  nothing; next to D2H +4 us (+2%); def +8 us (+4%) next to H2D. fix_hip: the reduce-scatter +1-2% but
                  the copies 94-95%, and a copy issued first holds 8 reduce-scatter calls 1.8 -> 26-28 ms. Input of the
                  section 4 breakdown in ../../fsdp-overlap-fix-MI455X.html; .txt is the PROG / CHECK lines of each run.
  figures/        the fix charts of ../../fsdp-overlap-MI455X.html, from hsa_engine/ (scripts/plot_fsdp_fix.py):
                    fix_gemm.png  the five GEMM-heavy scenarios, def vs both_e3
                    fix_all.png   every overlapped scenario, def / both / both_e3
                  and the charts of ../../fsdp-overlap-fix-MI455X.html (scripts/plot_fsdp_brief.py, Chinese labels):
                    default.png       every overlapped scenario of the customer bench, def only (noinplace/)
                    before_after.png  the nine of them that involve communication, def vs fix (noinplace/), plus
                                      both_e3 hatched where there is an all-gather (the in-place all-gather only drops
                                      its local input -> output copy; the reduce-scatter is the same in both)
                    free_cus.png      AG+GEMM / RS+GEMM from light_gemm/ (d_*, n_*), the Triton GEMM on 256 / 224 / 192 CUs,
                                      % of the same variant's solo
                  the other bars are % of the component alone in the def runs of the same job
