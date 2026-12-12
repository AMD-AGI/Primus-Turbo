# Tips: zero_gemm / HIP (Zero* collective GEMMs, device-posted SDMA) / gfx950

- (2026-12-12) MI355X SDMA rates (4 ranks of 8, 24-56 MiB per peer, one COPY_LINEAR <= 4 MiB each): one
  engine copies ~59 GB/s locally and writes a peer at ~58 GB/s, but reads a peer (remote-read pull) at only
  ~43 GB/s. A second engine per peer does nothing for writes (link-bound) and speeds reads up 15%
  (two engines ~52 GB/s per link). Measure the comm alone before choosing push or pull: the gfx1250 finding
  (pull at link speed on MI455X) does not carry over. zero_gemm_a2a: pull on the link engine plus an even
  engine that is no peer's link engine (round 2 of zero_gemm_a2a_hip_gfx950_20261212: op -9.3%).
- (2026-12-12) Only even engines start from a kernel doorbell (ROCM-32598), and KFD gives each engine 8 user
  queues for every process on the GPU. When extra queues go to other engines, make sure they do not land on
  another peer's link engine: two peers' copies on one engine was 50% slower than one engine per peer.
