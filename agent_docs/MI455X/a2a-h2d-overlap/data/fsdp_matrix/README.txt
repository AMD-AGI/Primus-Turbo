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
