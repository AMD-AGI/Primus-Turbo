###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Zero* SDMA poster (``csrc/kernels/zero/collective``) on one GPU: local buffers stand in for the
peers' banks and flags, so the packets the GPU writes (COPY_LINEAR, FENCE, POLL_REGMEM), the queue
assignment and the ring's wrap are checked without a second rank.
"""

import time

import pytest
import torch

from primus_turbo.pytorch.core.utils import is_gfx950, is_gfx1250
from primus_turbo.pytorch.kernels.zero.runtime import module as _module

pytestmark = [
    pytest.mark.gfx1250,
    pytest.mark.skipif(
        not (torch.cuda.is_available() and (is_gfx1250() or is_gfx950()) and _module() is not None),
        reason="the Zero* SDMA poster needs a build with Zero and a gfx1250 or gfx950 GPU",
    ),
]


class _Poster:
    """The poster with its post count, so that a wait can time out with the queues' state instead of
    hanging the stream."""

    def __init__(self, name, num_queues=8, first_engine=0):
        owner = f"test_zero_collective_poster/{name}"
        if _module().arch() == "gfx950":
            # a kernel's doorbell starts the queues of even engines only
            self.poster = _module().Poster(owner, [2 * (first_engine + i) % 16 for i in range(num_queues)])
        else:
            self.poster = _module().Poster(owner, num_queues, first_engine)
        self.posts = 0

    def post(self, src, chunks, chunk_bytes, dst, flags, value, src_peer_stride=0, counters=None, add=0):
        self.poster.post(
            chunks,
            src.data_ptr(),
            src_peer_stride,
            chunk_bytes,
            [d.data_ptr() for d in dst],
            [f.data_ptr() for f in flags],
            0 if counters is None else counters.data_ptr(),
            add,
            value,
        )
        self.posts += 1

    def state(self):
        """(engine read pointer, published write pointer, completed post) per queue."""
        return self.poster.queue_state()

    def join(self, timeout=30.0):
        start = time.monotonic()
        while any(done != self.posts for _, _, done, *_ in self.state()):
            if time.monotonic() - start > timeout:
                pytest.fail(
                    f"SDMA queues not done with post {self.posts} after {timeout}s: {self.state()}, "
                    f"stream idle: {torch.cuda.current_stream().query()}"
                )
            time.sleep(0.001)
        self.poster.join()
        torch.cuda.synchronize()


def _bytes(*shape, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda", generator=gen)


@pytest.mark.parametrize("num_queues", [1, 3, 8])
@pytest.mark.parametrize("peers,chunks", [(1, 1), (3, 4), (7, 5)])
def test_pieces_and_flags(num_queues, peers, chunks):
    """Every (peer, piece) lands where it belongs, from its own source, and raises its flag."""
    chunk = 65_552  # not a power of two
    src = _bytes(peers, chunks * chunk, seed=peers * 10 + chunks)
    dst = torch.zeros_like(src)
    flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
    poster = _Poster(f"pieces{num_queues}", num_queues)
    poster.post(src, chunks, chunk, list(dst), list(flags), 7, src_peer_stride=chunks * chunk)
    poster.join()
    assert torch.equal(dst, src)
    assert (flags == 7).all()


def test_pieces_split_into_packets():
    """A piece above the per-packet limit goes as several COPY_LINEAR packets."""
    chunk = (200 << 20) + 4096
    src = _bytes(2 * chunk, seed=3)
    dst = torch.zeros_like(src)
    flags = torch.zeros(2, dtype=torch.int64, device="cuda")
    poster = _Poster("split", 2)
    poster.post(src, 2, chunk, [dst], [flags], 11)
    poster.join()
    assert torch.equal(dst, src)
    assert (flags == 11).all()


def test_counter_gate():
    """Piece c waits in its engine until counter c's low dword equals the absolute target."""
    peers, chunks, chunk, start, add = 2, 3, 1 << 20, 1000, 5
    src = _bytes(chunks * chunk, seed=4)
    dst = torch.zeros(peers, chunks * chunk, dtype=torch.uint8, device="cuda")
    flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
    counters = torch.full((chunks,), start, dtype=torch.int64, device="cuda")
    poster = _Poster("gate", 4)
    poster.post(src, chunks, chunk, list(dst), list(flags), 9, counters=counters, add=start + add)
    torch.cuda.synchronize()

    def landed():
        time.sleep(0.05)
        f = flags.cpu()
        return [bool((f[:, c] == 9).all()) for c in range(chunks)], [
            bool((f[:, c] != 0).any()) for c in range(chunks)
        ]

    done, any_flag = landed()
    assert not any(any_flag), "copies started before their counters moved"
    assert not dst.any()
    counters[0] += add - 1
    torch.cuda.synchronize()
    assert not any(landed()[1]), "a piece started below its counter target"
    counters[0] += 1
    counters[2] += add
    torch.cuda.synchronize()
    done, any_flag = landed()
    assert done == [True, False, True] and not any_flag[1]
    counters[1] += add
    torch.cuda.synchronize()
    poster.join()
    assert torch.equal(dst, src.expand(peers, -1))
    assert (flags == 9).all()


def test_counter_gate_at_least():
    """gfx1250's gated pushes (zero_gemm_rs, zero_gemm_a2a): piece c waits until counter c has reached the
    absolute target; a counter bumped past it releases the piece, where an equality gate would hold its
    queue forever."""
    from primus_turbo.pytorch.kernels.zero.pusher import ZeroPusher

    if _module().arch() == "gfx950":
        pytest.skip("gfx950 gates on equality (test_counter_gate)")
    assert ZeroPusher._counter_ge()
    peers, chunks, chunk, target = 2, 2, 1 << 20, 1000
    src = _bytes(peers, chunks * chunk, seed=7)
    dst = torch.zeros_like(src)
    flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
    counters = torch.full((chunks,), target - 10, dtype=torch.int64, device="cuda")
    poster = _Poster("gate_counter_ge", 2)
    poster.poster.post_pieces(
        chunks,
        chunk,
        [s.data_ptr() for s in src],
        [d.data_ptr() for d in dst],
        [f.data_ptr() for f in flags],
        [counters.data_ptr()] * peers,
        target,
        True,
        3,
    )
    poster.posts += 1
    torch.cuda.synchronize()
    time.sleep(0.05)
    assert not flags.any(), "pieces started below their counter target"
    counters[0] += 9
    torch.cuda.synchronize()
    time.sleep(0.05)
    assert not flags.any(), "a piece started one below its counter target"
    counters[0] += 50  # past the target
    counters[1] += 10  # at the target
    poster.join()
    assert torch.equal(dst, src)
    assert (flags == 3).all()


def test_flag_gate_at_least():
    """POLL_REGMEM >=: piece (j, c) waits in its engine until flag (j, c) is at least the reference,
    and a flag past it releases the piece as well (the receivers' pulls of zero_gemm_a2a)."""
    peers, chunks, chunk, ref = 3, 2, 1 << 20, 5
    src = _bytes(peers, chunks * chunk, seed=6)
    dst = torch.zeros_like(src)
    gates = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
    flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
    poster = _Poster("gate_ge", 3)
    poster.poster.post_pieces(
        chunks,
        chunk,
        [s.data_ptr() for s in src],
        [d.data_ptr() for d in dst],
        [f.data_ptr() for f in flags],
        [g.data_ptr() for g in gates],
        ref,
        True,
        4,
    )
    poster.posts += 1
    torch.cuda.synchronize()
    time.sleep(0.05)
    assert not flags.any() and not dst.any(), "pieces started before their gates were set"
    # peer j's pieces wait in order on queue j: a held piece holds the ones behind it
    gates[0, 0] = ref - 1
    gates[1, 0], gates[1, 1] = ref, ref - 1
    gates[2, 0], gates[2, 1] = ref + 4, ref
    torch.cuda.synchronize()
    time.sleep(0.05)
    assert flags.cpu().tolist() == [[0, 0], [4, 0], [4, 4]]
    gates.fill_(ref + 7)
    poster.join()
    assert torch.equal(dst, src)
    assert (flags == 4).all()


def test_ring_wraps():
    """Enough posts to go round each queue's ring several times, without a host sync in between."""
    peers, chunks, chunk = 7, 64, 256
    srcs = [_bytes(chunks * chunk, seed=100 + i) for i in range(2)]
    dst = torch.zeros(peers, chunks * chunk, dtype=torch.uint8, device="cuda")
    flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
    poster = _Poster("wrap", 8)
    posts = 4000  # ~2.5 KB of packets per queue and post, a 4 MB ring
    for i in range(1, posts + 1):
        poster.post(srcs[i % 2], chunks, chunk, list(dst), list(flags), i)
    poster.join()
    assert (flags == posts).all()
    assert torch.equal(dst, srcs[posts % 2].expand(peers, -1))


def test_chain_signals_last():
    """gfx1250: a call's pushes before its last post no completion signal; join refuses to follow one,
    and after the last push (which signals on every queue, also those it has no pieces for) waits for
    the earlier pushes' copies as well."""
    if _module().arch() == "gfx950":
        pytest.skip("gfx950 signals every post (its ring-space convention)")
    chunk = 8 << 20
    poster = _Poster("chain_signal", 3)

    def pieces(peers, chunks, seed, value, **kw):
        src = _bytes(peers, chunks * chunk, seed=seed)
        dst = torch.zeros_like(src)
        flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
        poster.poster.post_pieces(
            chunks,
            chunk,
            [s.data_ptr() for s in src],
            [d.data_ptr() for d in dst],
            [f.data_ptr() for f in flags],
            [0] * peers,
            0,
            False,
            value,
            **kw,
        )
        poster.posts += 1
        return src, dst, flags, value

    for i in range(3):
        # the first push fills all 3 queues, the second only queue 0
        landed = [pieces(3, 4, 400 + 2 * i, 5 + i, chain=False, signal=False)]
        with pytest.raises(RuntimeError):
            poster.poster.join()
        landed.append(pieces(1, 1, 401 + 2 * i, 9 + i, chain=True))
        poster.poster.join()
        torch.cuda.synchronize()
        for src, dst, flags, value in landed:
            assert torch.equal(dst, src)
            assert (flags == value).all()
        assert all(done == poster.posts for _, _, done, *_ in poster.state())


def test_join_orders_source_reuse():
    """After join, the stream may overwrite the source: the copies have read it."""
    chunk = 32 << 20
    src = _bytes(chunk, seed=5)
    want = src.clone()
    dst = torch.zeros(3, chunk, dtype=torch.uint8, device="cuda")
    flags = torch.zeros(3, 1, dtype=torch.int64, device="cuda")
    poster = _Poster("join", 3)
    poster.post(src, 1, chunk, list(dst), list(flags), 1)
    poster.poster.join()
    src.zero_()
    poster.join()
    assert torch.equal(dst, want.expand(3, -1))


def test_pair():
    """A deferred post and another poster's post that names it as pair go in one launch, each on its
    own queues and with its own post count; single posts before and after keep the counts in step."""
    chunk = 65_552
    first = _Poster("pair_first", 3)
    second = _Poster("pair_second", 2, first_engine=3)

    def pieces(poster, peers, chunks, seed, value, **kw):
        src = _bytes(peers, chunks * chunk, seed=seed)
        dst = torch.zeros_like(src)
        flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
        poster.poster.post_pieces(
            chunks,
            chunk,
            [s.data_ptr() for s in src],
            [d.data_ptr() for d in dst],
            [f.data_ptr() for f in flags],
            [0] * peers,
            0,
            False,
            value,
            **kw,
        )
        poster.posts += 1
        return src, dst, flags, value

    landed = [pieces(first, 2, 3, 300, 1)]
    for i in range(3):
        landed.append(pieces(first, 3, 2, 301 + i, 2 + i, defer=True))
        with pytest.raises(RuntimeError):
            first.poster.join()
        landed.append(pieces(second, 3, 4, 311 + i, 12 + i, pair=first.poster))
    landed.append(pieces(second, 1, 1, 320, 20))
    first.join()
    second.join()
    for src, dst, flags, value in landed:
        assert torch.equal(dst, src)
        assert (flags == value).all()


def test_stream_join():
    """The path of the Zero* ops: post and join on the stream with no host wait in between, so the
    join kernel polls while the engines still write the queues' completion words."""
    chunk = 65_552
    poster = _Poster("stream_join", 3)
    for i, (peers, chunks) in enumerate([(1, 1), (3, 1), (3, 4), (3, 4), (7, 5), (7, 5)]):
        src = _bytes(peers, chunks * chunk, seed=200 + i)
        dst = torch.zeros_like(src)
        flags = torch.zeros(peers, chunks, dtype=torch.int64, device="cuda")
        poster.post(src, chunks, chunk, list(dst), list(flags), i + 1, src_peer_stride=chunks * chunk)
        poster.poster.join()
        joined = torch.cuda.Event()
        joined.record()
        start = time.monotonic()
        while not joined.query():
            if time.monotonic() - start > 10:
                pytest.fail(f"the stream join of post {i + 1} is not done after 10 s: {poster.state()}")
            time.sleep(0.001)
        assert torch.equal(dst, src)
        assert (flags == i + 1).all()
