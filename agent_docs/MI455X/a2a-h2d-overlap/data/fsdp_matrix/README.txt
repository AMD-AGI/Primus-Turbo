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
