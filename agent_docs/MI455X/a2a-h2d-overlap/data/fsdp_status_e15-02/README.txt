The customer bench (overlap_bench_v3_1.py) in the customer image, input of ../../fsdp-overlap-status-MI455X.html
(scripts/make_fsdp_status.py). 4 x MI455X, node ctheliosr-rck-g02-e15-02 after the 2026-12-03 platform update
(env.json: BIOS / IFWI / PMFW / driver), image amdprimus/amdprimus:gfx1250-minimax-poc-rocm10.3.0a20261117-bkc.20261130
(ROCm 10.3.0a20261117+bkc.20261130, torch 2.14.0, librccl.so.1 ncclGetVersion 23203 = RCCL 2.32.3 but a newer build
than tas-20261126 / tas-20261201: sha256 0a0a0153... vs fe8acbb4..., new knobs RCCL_CE_REDUCESCATTER, RCCL_FORCE_DDA,
RCCL_DDA_A2A_*, RCCL_CE_COLL_MIN/MAX_BYTES). All runs: one gpulock job per directory, variants alternating, torchrun
4 ranks; .json is the bench output, .txt its CHECK / PROG lines; overlap_bench_v3_1_fix.py is the bench used (FIX=1 =
COMM_MODE=ce RS_MODE=a2a COPY_PATH=hsa, as in ../fsdp_matrix; default = the customer script plus the four copy-first
scenarios H2D+AG, D2H+AG, H2D+RS, D2H+RS).
  status/     6 runs each (variants.txt): cust (overlap_bench_v3_1.py untouched), def (the bench defaults), fix (FIX=1).
              cust and def agree within 4 points. def: copies 100% in every scenario, copy-first all-gather 96-100%,
              AG+GEMM: GEMM 59% / AG 65%, RS+GEMM: GEMM 61% / RS 65%. Solo AG 967, RS 1008, H2D 90, D2H 97 GB/s,
              GEMM 2201 TF. fix: AG solo 54% of def, GEMM next to RS 75%, RS solo 86%. All 18 runs exit 0.
  path.txt    rank-0 NCCL_DEBUG lines: default all-gather / reduce-scatter = Algo RING proto SIMPLE, 256 channels
              (gridDim 256 x 256 threads); AG CE-scratch and DDA disqualified at 256 MiB total. FIX=1: AllGather algo CE
              (hipMemcpyBatchAsync), AlltoAll algo DDA (tas images: CE). RCCL_CE_REDUCESCATTER=1 + RS_MODE=ce: algo CE2.
  probes/     one-off runs, same image:
                probe/   path_tune (path.txt), path_fce (FIX=1 RCCL_FORCE_CE=1: AlltoAll still DDA), fce (its perf:
                         AG 520 GB/s), ms (RCCL_CE_MULTI_STREAMS=1: AG 519), nodda (RCCL_DDA_ENABLE=0: same as default)
                probe2/  RS_MODE=ce (reduce_scatter_tensor on the CTA_POLICY_ZERO communicator over windows): rsce (kernel,
                         as default), rsce_on (+RCCL_CE_REDUCESCATTER=1: CE2, 242 GB/s); CE all-gather knobs
                         NCCL_CE_CHUNK_SIZE=64M, RCCL_CE_COOP_LAUNCH=1, RCCL_CE_BATCH_ASYNC_ENABLE=0/1,
                         NCCL_CE_INTRA_GPU_MEMCPY_ENABLE=1: 517-579 GB/s
                ch/      2 runs, NCCL_MAX_NCHANNELS=128/64/32/16 on the defaults, KINDS=solo,comm+comp: the collectives
                         scale with the channels (16: AG 12%, RS 14% of default solo) but the GEMM beside them only
                         goes 59-61% -> 65-68%, so its loss is not just CUs taken
  h2d_d2h/    gpus.txt: the customer's examples/05-h2d-d2h (hipMemcpyAsync, pinned, 256 MiB, median of 5) in this image:
              one GPU at a time H2D 101.4-101.6 / D2H 96.9-97.8 GB/s, all 4 at once 330.3 / 386.4 GB/s total.
  figures/    status.png: every overlapped scenario of def, % of each component alone.
rocprofv3 1.5.1 in this image aborts at startup (around torchrun or around each rank: "api registration failed with
error code 16: Configuration request occurred outside of valid rocprofiler configuration period"), so no kernel trace.
