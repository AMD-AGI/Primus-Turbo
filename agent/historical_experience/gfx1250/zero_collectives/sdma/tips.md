# Tips: Zero* standalone collectives / SDMA (device-posted) / gfx1250

- (2026-12-12) Never put a queue that POLLs on a peer's flag on the same SDMA engine as a queue of this
  process that sends: with send queues on engines 0..Q-1 and receive queues on Q..2Q-1, Q > 8 wraps the
  receive queues onto send engines and every call stalls ~2.8 ms (a polling queue holds its engine until
  the scheduler's time slice ends; the peers' engines wait on each other in a cycle). Keep Q <= 8 when
  a receive poster exists.
- (2026-12-12) The xfer post kernel skips empty pieces together with their FENCEs: a signal-only
  (nocopy) xfer that must raise a flag per chunk needs bytes >= chunks * 256. A per-piece fence offset
  (+8 c) on a flag indexed by rank writes rank + c's slot: index such flags by (src, chunk).
- (2026-12-12) One-hop (direct into a symmetric out) AG / A2A: one piece per peer, each on its own
  engine. More pieces per peer only add sequential drains (AG 64 MiB ch 1/2/8: 185/199/215 us, RCCL 212);
  chunking pays only when the receiver consumes pieces early (two-hop copies, GEMM tiles, reduce).
- (2026-12-12) RCCL on MI455X (this image) runs AG / RS as ncclDevKernel_Generic with 256 workgroups x
  256 threads and A2A as a DDA TDM push kernel with 224 x 512: it takes (almost) every CU, which is why
  a concurrent GEMM slows ~20% (AG / RS) and ~5% (A2A) under RCCL.
- (2026-12-12) Local-memory reduce (R sources + 1 write, 16-byte plain loads, 512-thread workgroups,
  4 accesses per lane and source in flight): ~66 GB/s per workgroup, linear in workgroups up to 128
  (~6 TB/s). Doubling the loads in flight made it 25-30% slower (256 VGPRs + spills); the per-CU ceiling
  is not memory-level parallelism. Size the workgroup count so the reduce outruns the SDMA arrivals
  (R=4: ~2.3 TB/s of local traffic -> > 36 workgroups); 128 also slowed a concurrent GEMM less than 32
  (the RS ends sooner).
- (2026-12-12) SDMA small-message floor on MI455X (4 KiB, events around the call): empty post + join
  ~10.5 us (post kernel ~4.2, engine doorbell -> done ~2.6), remote write + FENCE ~18.5, two hops or a
  READY round trip ~25 (RCCL AG / A2A / RS 1 MiB ~21). No effect: POLL interval 0x1 / 0x4 / 0x10, moving
  the post's done wait after the packet writes, fusing the join into the post kernel (launch gaps are
  already hidden). Fewer queues than 8 (= items) saves ~1.5 us; fewer than the items costs a lot.
- (2026-12-12) Two-hop AG / A2A (bank -> out on the receiver) is bounded by the total bytes this GPU's
  engines move, ~1.1 TB/s when local copies and remote pushes mix (A2A: 1.75 m vs m one-hop): chunk
  counts do not move it. Beat RCCL at large sizes only with one hop (out mapped on the peers).
- (2026-12-13) A device-posted SDMA post can skip idle queues without breaking a per-queue done
  sequence: after the block's previous-post wait (done >= seq - 1, engine idle on that queue) the
  post kernel stores done = seq itself instead of ringing a FENCE-only post. Small calls then wait only
  on the engines they use (1-4 MiB rows +3-8%); fused ops that wait done >= seq - 1 are unaffected.
- (2026-12-13) Do not split a local (own-block) SDMA copy over idle engines next to remote pushes: sym
  AG / A2A 64 MiB-1 GiB got 7-8% slower (AG 1 GiB 2484 -> 2684 us). The local copy is not one-engine
  bound; more concurrent local streams take engine throughput from the pushes. The SDMA-only one-hop AG
  with a separate out is at the engines' total (~1.7 TB/s for 3 pushes + 1 local copy).
- (2026-12-13) RS pipelining by piece placement does not pay at 16-128 MiB: sequential pieces per link
  (num_queues = peers) cost ~7 us each; staggered two queues per link (num_queues 6, chunks 4) is no
  better than 2 concurrent pieces. The mid-size RS tail is the reduce of everything after the last
  arrival; only more reduce workgroups shrink it (192 / 256: -4 / -7% at 64 MiB; 256 slows a concurrent
  GEMM ~3% more than 128).
- (2026-12-13) hipStreamWaitValue32 is no cheaper than a tiny kernel for the join (3.25 vs 3.20 us
  single op between events; 4 waits 7.2 us): keep the join kernel.
