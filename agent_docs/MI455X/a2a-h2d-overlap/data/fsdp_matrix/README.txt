FSDP-style interference matrix on 4 x MI455X (ROCm 10.3, RCCL 2.32.3), default process group without device_id:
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
                    confirm/          the five kept variants, 3 runs alternating, KINDS=solo,comm+comp,triple,comm+copy,copy+comm
