###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Sign schemes and dS scaling for the gfx1250 FP8 (e4m3) attention kernels: shared Triton helpers, the per-call seed,
the per-row dS scale, and the compile hooks that keep the signs cheap.

Schemes (the attention counterpart of ``primus_turbo/pytorch/ops/scheme2.py``), selected by ``A4_SCHEME``:
  plain  no signs.
  s1     Scheme 1: the chained products (P V, the row sum P x ones, dV, dK, dQ; one 16x16x64 FP8 WMMA per K step)
         alternate the sign of their A operand on every K step and negate the accumulator on every step (C-negate);
         the output is multiplied by the sign of the last step. The negation is folded into the WMMA C-negate modifier
         (backward) or into the online-softmax alpha multiply (forward).
  s4     Scheme 4: Scheme 1 plus one random sign sigma per program tile of every product, Y = sigma F(sigma A): the
         tile runs Scheme 1's alternation with its phase shifted on sigma = -1 tiles. The single-WMMA products
         (Q K^T and dO V^T: K = head dim = 64, nothing to alternate) take sigma only (A4_QK=0: Q K^T plain).
  Default: the GEMM scheme (NUMBUG_SCHEME s1 -> s1, s4 -> s4, unset -> plain). Every FP8 product of the attention
  kernels runs the selected scheme; there is no per-product fallback.

sigma of a tile = bit 0 of fmix32(ps ^ fmix32(tile key)), ps = fmix32(fmix32(word) ^ salt): one salt per product, and
one 32-bit seed word per attention call. PRIMUS_TURBO_S4_SIGN=hash: the word is a hash of the inputs instead, per
call (content_word: 64 evenly spaced elements each of q, k and v; PRIMUS_TURBO_S4_ATTN_KEY=call, default) or per
program tile from the tile's own operand rows (tile word, PRIMUS_TURBO_S4_ATTN_KEY=tile; see _tile_word), so the signs
depend on the inputs only (same inputs, e.g. an activation recompute, give the same bits; no step seed, no call
counter). Otherwise (seed, default)
the word is derived on the device from the GEMMs' Scheme 4 device seed (scheme2.dseed(), renewed by
scheme2.set_iteration(step)), a per-layer key (NUMBUG_SEED, layer, data-parallel rank; the scheme2.key() derivation)
and a per-layer call counter that advances in-stream once per forward call:
  word = dseed ^ fmix32(layer_key + counter).
The forward kernel stores the word with the call's scales, so the backward of that call reuses it. A CUDA-graph replay
re-reads the device seed and advances the counter: new signs on every replay, bit-identical to an eager call from the
same state.

dS scale (GPTOSS_FP8_ATTN_DS_ROW, default 1): the dS operand of the dQ product is scaled per query row and the dS^T
operand of the dK product per key row, by a power of two from the running row amax of the tiles seen so far (online,
like the softmax max): the fp32 accumulator is rescaled by the exact power-of-two ratio when the scale drops. With
the per-tensor scale alone, rows far below the tensor amax lose most of their dS entries to e4m3 underflow.
"""

import itertools
import os
import re as _re
import zlib

import torch
import triton
import triton.language as tl

M32 = 0xFFFFFFFF

# ----------------------------------------------------------------------------------------------
# scheme selection
# ----------------------------------------------------------------------------------------------
_GEMM_SCHEME = os.environ.get("NUMBUG_SCHEME", "")
_ATTN_DEFAULT = {"": "plain", "s1": "s1", "s4": "s4"}


def _select_scheme():
    s = os.environ.get("A4_SCHEME")
    if s is None:
        if _GEMM_SCHEME not in _ATTN_DEFAULT:
            raise RuntimeError(f"FP8 attention: NUMBUG_SCHEME={_GEMM_SCHEME} has no attention counterpart (plain / s1 / "
                               "s4); set A4_SCHEME explicitly")
        return _ATTN_DEFAULT[_GEMM_SCHEME]
    if s not in ("plain", "s1", "s4"):
        raise ValueError(f"A4_SCHEME={s!r}: expected plain, s1 or s4")
    gemm = _ATTN_DEFAULT.get(_GEMM_SCHEME)
    if gemm is not None and gemm != s and os.environ.get("A4_SCHEME_MIXED", "0") != "1":
        raise RuntimeError(f"FP8 attention: A4_SCHEME={s} but the GEMMs run NUMBUG_SCHEME={_GEMM_SCHEME or '(plain)'}; "
                           "every FP8 product runs one scheme (A4_SCHEME_MIXED=1 allows a mixed setup)")
    return s


SCHEME = _select_scheme()
SCH = {"plain": 0, "s1": 1, "s4": 4}[SCHEME]
# Q K^T (and the backward's recomputations of it) with Scheme 4 sigma on its tiles (default on, so every FP8 product
# runs the scheme; A4_QK=0 leaves Q K^T plain: its floor bias only shifts lse, O / dQ / dK / dV move < 1e-6)
QK_SIG = os.environ.get("A4_QK", "1") == "1"
# sigma granularity: tile = one sigma per program tile (default; the loop-carried sign stays one scalar), row = one per
# row of A (same expectation, smaller per-call spread, more VALU work)
SGRAN = {"row": 0, "tile": 1}[os.environ.get("A4_SGRAN", "tile")]
# implementation of the per-step sign of the e4m3 P / dS operands (every mode gives the same bits):
#   mul   an fp32 multiply by sigma tau_t before the e4m3 cast;
#   xor   a sign-bit XOR of the e4m3 bytes after the cast (one 64-bit XOR pair per 8 values through the LLIR hook);
#   x32s  xor, and dK / dV's dS^T takes tau through the dP scale and the -ds_mul delta row (no second XOR);
#   neg   the sign folded into the cast itself (the VOP3 NEG source modifier of v_cvt_scalef32_pk8_fp8_f32, through
#         the LLIR + assembly hooks; the loops are unrolled by 2 and versioned on the tile sigma).
PSIGN_CODES = {"mul": 0, "xor": 1, "x32s": 2, "neg": 3}
PSIGN = PSIGN_CODES[os.environ.get("A4_PSIGN", "mul")]
# the per-kernel defaults of the kernel modules apply unless A4_PSIGN / A4_XBR select one global mode
TUNED_DEFAULTS = "A4_PSIGN" not in os.environ and "A4_XBR" not in os.environ
X32_HOOK = os.environ.get("A4_X32", "1") == "1"
# seed word made wave-uniform (SGPR) before the hash (_uni)
UNI = tl.constexpr(os.environ.get("A4_UNI", "1") == "1")
# PSIGN neg: a full scheduling barrier between the two steps of an unrolled pair
SB = tl.constexpr(os.environ.get("A4_SB", "1") == "1")
# per-row dS scaling (see the module docstring); 0: the per-tensor scale only
DS_ROW = os.environ.get("GPTOSS_FP8_ATTN_DS_ROW", "1") == "1"

# per-product salts of the call seed (fmix32(fmix32(word) ^ salt) = the product's seed)
SALTS = dict(QKF=0x2545F491, PV=0x6A09E667, QKB=0xBB67AE85, DPB=0x3C6EF372, DKV=0xA54FF53A, QKQ=0x510E527F, DQ=0x9B05688C)
SALT_QKF, SALT_PV, SALT_QKB, SALT_DPB, SALT_DKV, SALT_QKQ, SALT_DQ = (tl.constexpr(SALTS[k]) for k in
                                                                       ("QKF", "PV", "QKB", "DPB", "DKV", "QKQ", "DQ"))


# ----------------------------------------------------------------------------------------------
# Triton helpers: hash, signs
# ----------------------------------------------------------------------------------------------
@triton.jit
def _fmix(x):
    """murmur3 fmix32 (uint32 -> uint32), a bijection."""
    x = x ^ (x >> 16)
    x = x * 0x85EBCA6B
    x = x ^ (x >> 13)
    x = x * 0xC2B2AE35
    return x ^ (x >> 16)


@triton.jit
def _uni(x):
    """x (int32 scalar, wave-uniform by construction) -> an SGPR copy (v_readfirstlane_b32). Without it the seed word
    arrives in a VGPR and LLVM's divergence analysis treats everything derived from it as divergent: the seed hash
    runs on the VALU and a branch on the tile sigma becomes an exec-mask (structurized) branch that keeps the values
    of both sides live (fwd sigma versioning: 538 spills). The bits are unchanged (every lane holds the same word)."""
    return tl.inline_asm_elementwise("v_readfirstlane_b32 $0, $1", "=s,v", [x], dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _sb(x):
    """scheduling-barrier marker (x: a scalar int32); the LLIR hook _p8sign turns it into llvm.amdgcn.sched.barrier(0)."""
    if SB:
        tl.inline_asm_elementwise("; fp8attn_sched_barrier", "=s,s", [x], dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _pseed(SEED, salt: tl.constexpr):
    """the product seed of this call: fmix32(fmix32(word) ^ salt), word = the per-call seed word (device memory)."""
    if UNI:
        w = _uni(tl.load(SEED).to(tl.int32))
    else:
        w = tl.load(SEED)
    return _fmix(_fmix(w.to(tl.uint32)) ^ salt)


@triton.jit
def _pseedw(w, salt: tl.constexpr):
    """_pseed from a seed word loaded earlier (A4_SEED_LATE: the load is issued ahead of the Q tile, the readfirstlane
    and the hash run after it); same bits."""
    if UNI:
        w = _uni(w.to(tl.int32))
    return _fmix(_fmix(w.to(tl.uint32)) ^ salt)


@triton.jit
def _rsign(ps, key):
    """sigma(key) in {+1., -1.} (fp32): bit0(fmix32(ps ^ fmix32(key))); key: int tensor >= 0 (unique per row)."""
    h = _fmix(ps ^ _fmix(key.to(tl.uint32)))
    return 1.0 - 2.0 * (h & 1).to(tl.float32)


@triton.jit
def _sig(ps, key, FS: tl.constexpr):
    """sigma(key) (FS 0), or forced +1 (FS 1) / -1 (FS 2) for the definition tests."""
    if FS == 1:
        return tl.full(key.shape, 1.0, dtype=tl.float32)
    elif FS == 2:
        return tl.full(key.shape, -1.0, dtype=tl.float32)
    else:
        return _rsign(ps, key)


@triton.jit
def _skey(rowkey, tilekey, SGRAN: tl.constexpr):
    """the sigma key of each row: its own (SGRAN 0: one sigma per row) or its program's (SGRAN 1: one sigma per
    program tile, a random phase of the Scheme 1 alternation, uniform across the wave)."""
    if SGRAN:
        return tl.zeros_like(rowkey) + tilekey
    else:
        return rowkey


@triton.jit
def _sigk(ps, rowkey, tilekey, SGRAN: tl.constexpr, FS: tl.constexpr):
    """sigma of each row (SGRAN 0: sigma(rowkey)) or of the program tile (SGRAN 1: sigma(tilekey) hashed as a scalar,
    then splat: no per-row hash, no layout conversion, and the loop-carried sign stays uniform for the compiler)."""
    if SGRAN:
        if FS == 1:
            return tl.full(rowkey.shape, 1.0, dtype=tl.float32)
        elif FS == 2:
            return tl.full(rowkey.shape, -1.0, dtype=tl.float32)
        else:
            return tl.full(rowkey.shape, 0.0, dtype=tl.float32) + _rsign(ps, tilekey)
    else:
        return _sig(ps, rowkey, FS)


@triton.jit
def _sig1(ps, tilekey, FS: tl.constexpr):
    """the tile sigma as a scalar (forward, SGRAN 1): the loop-carried sign stays one scalar register."""
    if FS == 1:
        return ps.to(tl.float32) * 0.0 + 1.0
    elif FS == 2:
        return ps.to(tl.float32) * 0.0 - 1.0
    else:
        return _rsign(ps, tilekey)


@triton.jit
def _col(sg, SGT: tl.constexpr):
    """a per-row sign as a column (sg[:, None]), or the scalar tile sign as is (SGT)."""
    if SGT:
        return sg
    else:
        return sg[:, None]


@triton.jit
def _xsign8(x8, sg):
    """x8 (e4m3) * sg (+-1., broadcastable) as an exact sign-bit XOR."""
    m = tl.where(sg < 0, -128, 0).to(tl.int8)
    return (x8.to(tl.int8, bitcast=True) ^ m).to(x8.dtype, bitcast=True)


@triton.jit
def _cvt8(x, dt: tl.constexpr, NEG: tl.constexpr):
    """x (fp32) -> e4m3, negated if NEG (static): a constant sign-bit XOR after the cast; the _p8sign / _negasm hooks
    fold it into the conversion's NEG source modifier (without the hooks the XOR stays: same bits, slower)."""
    if NEG:
        return (x.to(dt).to(tl.int8, bitcast=True) ^ -128).to(dt, bitcast=True)
    else:
        return x.to(dt)



# ----------------------------------------------------------------------------------------------
# per-call seed word
# ----------------------------------------------------------------------------------------------
_LAYER_IDS = itertools.count()
# PRIMUS_TURBO_S4_SIGN=hash (scheme2.S4_SIGN): Scheme 4 word from the call's inputs (content_word), not CallSeed
S4_HASH = os.environ.get("PRIMUS_TURBO_S4_SIGN", "seed").lower() == "hash"
CW_NS = 64  # elements sampled per input tensor


@triton.jit
def _xor2(a, b):
    return a ^ b


@triton.jit
def _cw_part(X, n, d1, d2, d3, s0, s1, s2, s3, T: tl.constexpr, NS: tl.constexpr):
    """XOR over NS evenly spaced logical elements p_i = i n // NS of the 4-D 16-bit tensor X (sizes [., d1, d2, d3],
    strides s0..s3) of fmix32(bits(x[p_i]) ^ fmix32((T NS + i) ^ 0x9E3779B9))."""
    i = tl.arange(0, NS)
    p = (i.to(tl.int64) * n) // NS
    i3 = p % d3
    p = p // d3
    i2 = p % d2
    p = p // d2
    i1 = p % d1
    i0 = p // d1
    x = tl.load(X + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3)
    b = (x.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF).to(tl.uint32)
    e = _fmix(b ^ _fmix((i + T * NS).to(tl.uint32) ^ 0x9E3779B9))
    return tl.reduce(e, 0, _xor2)


@triton.jit
def _content_word_kernel(Q, K, V, WORD,
                         nq, q1, q2, q3, qs0, qs1, qs2, qs3,
                         nk, k1, k2, k3, ks0, ks1, ks2, ks3,
                         nv, v1, v2, v3, vs0, vs1, vs2, vs3, NS: tl.constexpr):
    """WORD = fmix32(part(q) ^ part(k) ^ part(v) ^ 0x2545F491) (one program; _cw_part)."""
    h = _cw_part(Q, nq, q1, q2, q3, qs0, qs1, qs2, qs3, 0, NS)
    h = h ^ _cw_part(K, nk, k1, k2, k3, ks0, ks1, ks2, ks3, 1, NS)
    h = h ^ _cw_part(V, nv, v1, v2, v3, vs0, vs1, vs2, vs3, 2, NS)
    tl.store(WORD, _fmix(h ^ 0x2545F491).to(tl.int32, bitcast=True))


def content_word(q, k, v, out=None):
    """Scheme 4 seed word of one attention call from its inputs (PRIMUS_TURBO_S4_SIGN=hash): int32 [1] device tensor,
    a deterministic function of 3 x CW_NS sampled elements of q, k, v (4-D, 16-bit, any strides) and their sizes. Same
    inputs -> same word, so the forward and its recompute draw the same tile signs; the word changes with the data."""
    word = torch.empty((1,), dtype=torch.int32, device=q.device) if out is None else out
    args = []
    for t in (q, k, v):
        if t.dim() != 4 or t.element_size() != 2 or t.numel() == 0:
            raise RuntimeError(f"FP8 attention content word: needs non-empty 4-D 16-bit inputs, got {tuple(t.shape)} "
                               f"{t.dtype}")
        args += [t.numel(), t.shape[1], t.shape[2], t.shape[3], *t.stride()]
    _content_word_kernel[(1,)](q, k, v, word, *args, NS=CW_NS, num_warps=1)
    return word


def content_word_ref(q, k, v) -> int:
    """Host reference of content_word (int32 bits)."""
    from primus_turbo.pytorch.ops import scheme2

    def part(t, T):
        h = 0
        n = t.numel()
        flat = t.contiguous().view(torch.int16).reshape(-1).cpu()
        for i in range(CW_NS):
            b = int(flat[(i * n) // CW_NS]) & 0xFFFF
            h ^= scheme2._fmix_i(b ^ scheme2._fmix_i(((T * CW_NS + i) & M32) ^ 0x9E3779B9))
        return h

    return _i32(scheme2._fmix_i(part(q, 0) ^ part(k, 1) ^ part(v, 2) ^ 0x2545F491))


# Per-tile content words (PRIMUS_TURBO_S4_SIGN=hash with PRIMUS_TURBO_S4_ATTN_KEY=tile; =call, the default: one
# content_word per call). Every program hashes its own operands, as the GEMM tiles do (scheme2.content_key_ref):
#   tile word = the base key (NUMBUG_SEED only, tile_key_base) folded by chained fmix32 with 4 int32 words of one row
#   of each operand: word i at byte offset 4 ((i L / 4) / 4) of a row of L bytes, i = 0..3, operands in the order
#   Q, K, V (forward; GPT-OSS: the bf16 Q the kernel quantizes), Q8, K8, V8, dO8 (backward); the row is the tile's
#   first row (query tiles: its first query row; key tiles: its first key row, the same index in the query-side
#   tensors), at the tile's first query head and its kv head.
# The word takes the place of the call word in sigma = bit0(fmix32(ps ^ fmix32(tile key))), ps = fmix32(fmix32(word)
# ^ product salt). The kernels read the base key through their SEED / SDS pointer (the forward stores it for the
# backward, as the call word). No extra launch; same inputs -> same signs, in every kernel and call.
# Not the default: on gfx1250 the tile word costs +1.6% on the GPT-OSS window attention (backward +2.5%) and +1.7% on
# FLUX vs the seed word, the per-call word +0.4%; the per-call word's coordinate mixing keeps the tile signs
# independent (balance and lag correlations at the iid level), it only re-draws all tiles together.
ATTN_KEY = os.environ.get("PRIMUS_TURBO_S4_ATTN_KEY", "call").lower()
if ATTN_KEY not in ("tile", "call"):
    raise ValueError(f"PRIMUS_TURBO_S4_ATTN_KEY={ATTN_KEY!r}: expected tile or call")
S4_TILE = S4_HASH and ATTN_KEY == "tile"
_TWK = {}


def attn_base_key() -> int:
    """Base key of the per-tile content words (int32 bits): NUMBUG_SEED only (constant over a run)."""
    from primus_turbo.pytorch.ops import scheme2

    return _i32(zlib.crc32(f"{scheme2.SEED}/s4hash/attn".encode()) * 0x9E3779B1)


def tile_key_base(device) -> torch.Tensor:
    """int32 [1] device tensor holding attn_base_key() (created once per device, never rewritten)."""
    d = torch.device(device)
    if d.index is None:
        d = torch.device(d.type, torch.cuda.current_device())
    t = _TWK.get(d)
    if t is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FP8 attention per-tile hash: create the base key outside a CUDA graph capture (one "
                               "eager call first)")
        t = _TWK[d] = torch.full((1,), attn_base_key(), dtype=torch.int32, device=d)
    return t


def check_tile_operands(*ts):
    """the per-tile word reads int32 words of operand rows: every operand needs a 4-byte aligned base, rows of a
    multiple of 16 bytes (the head dim contiguous) and 4-byte aligned row / head / batch strides."""
    for t in ts:
        es = t.element_size()
        if (t.dim() != 4 or t.stride(3) != 1 or t.data_ptr() % 4 or (t.shape[3] * es) % 16
                or any((t.stride(i) * es) % 4 for i in range(3))):
            raise RuntimeError(f"FP8 attention per-tile hash: operand {tuple(t.shape)} {t.dtype} strides {t.stride()} "
                               f"at {t.data_ptr() % 16} mod 16 is not word-aligned (set PRIMUS_TURBO_S4_ATTN_KEY=call)")


@triton.jit
def _tw4(p, L: tl.constexpr):
    """4 int32 words of a row of L bytes at p (any element pointer): word i at byte offset 4 ((i L / 4) / 4)."""
    p32 = p.to(tl.pointer_type(tl.int32))
    return (tl.load(p32), tl.load(p32 + (L // 4) // 4), tl.load(p32 + (2 * L // 4) // 4),
            tl.load(p32 + (3 * L // 4) // 4))


@triton.jit
def _twf(h, w0, w1, w2, w3):
    """h (uint32) <- fmix32(h ^ w_i), i = 0..3."""
    h = _fmix(h ^ w0.to(tl.uint32, bitcast=True))
    h = _fmix(h ^ w1.to(tl.uint32, bitcast=True))
    h = _fmix(h ^ w2.to(tl.uint32, bitcast=True))
    return _fmix(h ^ w3.to(tl.uint32, bitcast=True))


@triton.jit
def _tile_word(KEY, p0, L0: tl.constexpr, p1, L1: tl.constexpr, p2, L2: tl.constexpr, p3, L3: tl.constexpr,
               N: tl.constexpr):
    """the per-tile content word (int32): base key KEY[0] folded with 4 words of each of the N (3 or 4) operand rows
    p0..p3 (rows of L0..L3 bytes; p3 unread for N 3). All loads are issued before the fold."""
    k = tl.load(KEY)
    a0, a1, a2, a3 = _tw4(p0, L0)
    b0, b1, b2, b3 = _tw4(p1, L1)
    c0, c1, c2, c3 = _tw4(p2, L2)
    if N == 4:
        d0, d1, d2, d3 = _tw4(p3, L3)
    h = _twf(k.to(tl.uint32, bitcast=True), a0, a1, a2, a3)
    h = _twf(h, b0, b1, b2, b3)
    h = _twf(h, c0, c1, c2, c3)
    if N == 4:
        h = _twf(h, d0, d1, d2, d3)
    return h.to(tl.int32, bitcast=True)


@triton.jit
def _pst(SEED, tw, salt: tl.constexpr, TW: tl.constexpr):
    """the product seed from the tile word tw (TW) or from the call word at SEED."""
    if TW:
        return _pseedw(tw, salt)
    else:
        return _pseed(SEED, salt)


def tile_word_ref(key: int, rows) -> int:
    """Host reference of _tile_word: rows = 1-D tensors (one operand row each, any dtype, in fold order)."""
    from primus_turbo.pytorch.ops import scheme2

    h = key & M32
    for r in rows:
        b = r.contiguous().view(torch.uint8).cpu()
        L = b.numel()
        w = b[: L - L % 4].view(torch.int32)
        for i in range(4):
            h = scheme2._fmix_i(h ^ (int(w[(i * L // 4) // 4]) & M32))
    return _i32(h)



def next_layer_id() -> int:
    """Default layer index of a new attention state: creation order in this process."""
    return next(_LAYER_IDS)


def _i32(x: int) -> int:
    x &= M32
    return x - (1 << 32) if x >= 1 << 31 else x


def layer_key(layer: int) -> int:
    """Per-layer key (int32 bits): the scheme2.key() derivation under NUMBUG_SEED, the attention layer index and the
    data-parallel rank (activation-side key: rank 0 is the rank-free key)."""
    from primus_turbo.pytorch.ops import scheme2

    r = scheme2.DP_RANK[0] if scheme2.DPKEY else 0
    sfx = f"/dp{r}" if r else ""
    return _i32(zlib.crc32(f"{scheme2.SEED}/attn/L{int(layer)}{sfx}".encode()) * 0x9E3779B1)


@triton.jit
def _seed_word_kernel(DSEED, CTR, WORD, key):
    """WORD = dseed ^ fmix32(key + counter); counter += 1 (one program: in-stream, replayed by CUDA graphs)."""
    c = tl.load(CTR)
    d = tl.load(DSEED)
    h = _fmix((c + key).to(tl.uint32, bitcast=True))
    tl.store(WORD, d ^ h.to(tl.int32, bitcast=True))
    tl.store(CTR, c + 1)


def seed_word_ref(dseed: int, key: int, counter: int) -> int:
    """Host reference of _seed_word_kernel (int32 bits)."""
    from primus_turbo.pytorch.ops import scheme2

    h = int(scheme2._fmix_t(torch.tensor((key + counter) & M32, dtype=torch.int64)))
    return _i32((dseed & M32) ^ h)


class CallSeed:
    """Per attention layer: the device counter and the word of the current call (int32 [1] each)."""

    def __init__(self, layer=None):
        self.layer = next_layer_id() if layer is None else int(layer)
        self.ctr = None
        self.word = None
        self._key = None

    def ensure(self, device):
        if self.word is None:
            self.ctr = torch.zeros((1,), dtype=torch.int32, device=device)
            self.word = torch.zeros((1,), dtype=torch.int32, device=device)

    def next(self, device, what="FP8 attention"):
        """Advance to the next call (Scheme 4): the word tensor the forward kernels read."""
        from primus_turbo.pytorch.ops import scheme2

        if scheme2.TILE:
            scheme2._s4_launch(what)
        if self._key is None:
            self._key = layer_key(self.layer)
        _seed_word_kernel[(1,)](scheme2.dseed(device), self.ctr, self.word, self._key, num_warps=1)
        return self.word


# ----------------------------------------------------------------------------------------------
# per-row dS scale
# ----------------------------------------------------------------------------------------------
# The row multiplier r is carried as its biased fp32 exponent eb (int32): r = 2^(eb - 127). The running row amax starts
# at DS_ROW_FLOOR = 2^-100, so eb stays in [6, 235] for any amax (inf / NaN included) without a clamp, and every
# ratio / reciprocal below is a normal power of two built from exponent bits (exact; no division).
DS_ROW_FLOOR = tl.constexpr(2.0 ** -100)


@triton.jit
def _ds_row_eb(amax):
    """biased exponent of the largest power of two r with r amax <= 448 (amax >= DS_ROW_FLOOR, fp32): r amax in
    (224, 448]."""
    bits = amax.to(tl.int32, bitcast=True)
    big = ((bits & 0x7FFFFF) > 0x600000).to(tl.int32)   # mantissa > 1.75: 2^8 amax would exceed 448
    return 262 - (bits >> 23) - big                     # r = 2^(135 - e - big), e the biased exponent of amax


@triton.jit
def _ds_row_pow2(eb):
    """2^(eb - 127) for a biased exponent eb in [1, 254]."""
    return (eb << 23).to(tl.float32, bitcast=True)


@triton.jit
def _ds_row_init(zeros):
    """(running row amax, multiplier exponent) at the start of a row block; zeros: fp32 [R] in the row layout."""
    rmax = zeros + DS_ROW_FLOOR
    return rmax, _ds_row_eb(rmax)


@triton.jit
def _ds_row_step(acc, rmax, reb, ds):
    """one step of the online row scale. rmax: running row amax of ds [R, C] (fp32, per-tensor units); reb: the
    exponent of the current row multipliers. Returns (acc rescaled by the power-of-two ratio of the new and the old
    multiplier, rmax, the new exponent, ds times the new multiplier)."""
    rmax = tl.maximum(rmax, tl.max(tl.abs(ds), 1))
    eb = _ds_row_eb(rmax)
    acc = acc * _ds_row_pow2(tl.maximum(eb - reb, -126) + 127)[:, None]
    return acc, rmax, eb, ds * _ds_row_pow2(eb)[:, None]


@triton.jit
def _ds_row_unscale(acc, reb):
    """acc divided by the final row multipliers: a multiply by 2^(127 - eb), exact."""
    return acc * _ds_row_pow2(254 - reb)[:, None]


# ----------------------------------------------------------------------------------------------
# compile hooks
# ----------------------------------------------------------------------------------------------
# C-negate fold (gfx1250): `tl.dot(a, b, -acc)` -> the fneg folded into the WMMA's C-negate modifier
# (neg_lo:[0,0,1]) of llvm.amdgcn.wmma.f32.16x16x64.fp8.fp8, in the registered kernels only (register_kernels).
_FN_WMMA = _re.compile(r"(call <8 x float> @llvm\.amdgcn\.wmma\.f32\.16x16x64\.(?:fp8|bf8)\.(?:fp8|bf8)[^(]*\("
                       r"<8 x i32> [^,]+, <8 x i32> [^,]+, )i16 (\d+), <8 x float> (%[\w.]+)")
_FN_DEF = _re.compile(r"^\s*(%[\w.]+) = (.*)$")
_FN_INS = _re.compile(r"insertelement <8 x float> (poison|undef|%[\w.]+), float (%[\w.]+|[-+0-9.e]+), i(?:32|64) (\d+)")
_FN_FNEG_S = _re.compile(r"fneg (?:\w+ )*float (%[\w.]+)")
_FN_FNEG_V = _re.compile(r"fneg (?:\w+ )*<8 x float> (%[\w.]+)")
FOLD_STATS = {}
FOLD_KERNELS = set()


def _fold(ll):
    kn = [k for k in FOLD_KERNELS if f"@{k}" in ll]
    if not kn:
        return ll
    lines = ll.split("\n")
    defs = {}
    for l in lines:
        m = _FN_DEF.match(l)
        if m:
            defs[m.group(1)] = m.group(2)

    def chain(c):
        elems = [None] * 8
        cur = c
        while cur in defs:
            m = _FN_INS.match(defs[cur])
            if not m:
                return None
            base, val, idx = m.group(1), m.group(2), int(m.group(3))
            if elems[idx] is None:
                if val not in defs:
                    return None
                f = _FN_FNEG_S.match(defs[val])
                if not f:
                    return None
                elems[idx] = f.group(1)
            cur = base
            if cur in ("poison", "undef"):
                break
        if cur not in ("poison", "undef") or any(e is None for e in elems):
            return None
        return elems

    out, uid = [], 0
    st = FOLD_STATS.setdefault(kn[0], {"seen": 0, "folded": 0})
    for l in lines:
        m = _FN_WMMA.search(l)
        if m:
            st["seen"] += 1
            mod, c = int(m.group(2)), m.group(3)
            newc, pre = None, []
            if c in defs and _FN_FNEG_V.match(defs[c]):
                newc = _FN_FNEG_V.match(defs[c]).group(1)
            else:
                el = chain(c)
                if el is not None:
                    prev = "poison"
                    ind = _re.match(r"^\s*", l).group(0)
                    for j, e in enumerate(el):
                        uid += 1
                        nm = f"%cnfold{uid}"
                        pre.append(f"{ind}{nm} = insertelement <8 x float> {prev}, float {e}, i64 {j}")
                        prev = nm
                    newc = prev
            if newc is not None:
                st["folded"] += 1
                l = l[:m.start()] + m.group(1) + f"i16 {mod ^ 1}, <8 x float> {newc}" + l[m.end():]
                out.extend(pre)
        out.append(l)
    return "\n".join(out)


# P8 sign hooks (A4_PSIGN xor / x32s / neg), in the registered kernels only.
# LLIR (_p8sign): per `%c = call <2 x i32> @llvm.amdgcn.cvt.scalef32.pk8.fp8.f32(<8 x float> %x, float 1.0)` whose
# 8 bytes (bitcast <8 x i8>, extractelement k) are all XOR'd with one i8 value:
#   mask %m (not constant): `xor <2 x i32> %c, splat(zext(%m) * 0x01010101)` once, the 8 byte XORs become extracts of
#     its bytes (the backend otherwise legalizes v4i8 XOR byte-wise: v_xor_b16 / v_lshlrev_b16 / v_bitop3_b16);
#   constant -128 (_cvt8 NEG), and the cast has no other use: the cast's scale becomes -1.0 (a marker: the hardware
#     ignores the scale's sign) and the XORs become no-ops (or 0).
# amdgcn (_negasm): every `v_cvt_scalef32_pk8_fp8_f32 v[D:D+1], v[S:S+7], -1.0` -> two .long words, the assembler's
#   own encoding of the 1.0 form with the src0 NEG bit (word1 bit 29) set; the count must equal the LLIR marks.
P8_KERNELS = set()
P8_STATS = {}
_PS_CVT = _re.compile(r"^(\s*)(%[\w.]+) = (?:tail )?call <2 x i32> @llvm\.amdgcn\.cvt\.scalef32\.pk8\.fp8\.f32\("
                      r"<8 x float> (%[\w.]+), float 1\.000000e\+00\)(.*)$")
_PS_BC = _re.compile(r"^\s*(%[\w.]+) = bitcast <2 x i32> (%[\w.]+) to <8 x i8>")
_PS_EX = _re.compile(r"^\s*(%[\w.]+) = extractelement <8 x i8> (%[\w.]+), i(?:32|64) (\d+)")
_PS_SH = _re.compile(r"^\s*(%[\w.]+) = shufflevector <8 x i8> (%[\w.]+), <8 x i8> (poison|undef), <(\d+) x i32> <(i32 \d+(?:, i32 \d+)*)>")
_PS_XOR = _re.compile(r"^(\s*)(%[\w.]+) = xor (i8|<\d+ x i8>) (%[\w.]+|-?\d+|splat \(i8 -?\d+\)), (%[\w.]+|-?\d+|splat \(i8 -?\d+\))(.*)$")
_PS_SPLATC = _re.compile(r"^splat \(i8 (-?\d+)\)$")
_PS_SPLATS = _re.compile(r"^\s*(%[\w.]+) = shufflevector <\d+ x i8> (%[\w.]+), <\d+ x i8> (?:poison|undef), <\d+ x i32> zeroinitializer")
_PS_INS0 = _re.compile(r"^\s*%[\w.]+ = insertelement <\d+ x i8> (?:poison|undef), i8 (%[\w.]+|-?\d+), i(?:32|64) 0")
_PS_K32 = "splat (i32 -2139062144)"
_PS_XW = _re.compile(r"^(\s*)(%[\w.]+) = xor (<2 x i32>) (%[\w.]+|splat \(i32 -?\d+\)), (%[\w.]+|splat \(i32 -?\d+\))(.*)$")
_PS_XB = _re.compile(r"^(\s*)(%[\w.]+) = xor (<8 x i8>) (%[\w.]+|splat \(i8 -?\d+\)), (%[\w.]+|splat \(i8 -?\d+\))(.*)$")
_PS_SBM = _re.compile(r'^(\s*)(?:(%[\w.]+) = )?(?:tail )?call i32 asm sideeffect "; fp8attn_sched_barrier", "=s,s"\(i32 ([^)]+)\)')
_I8XV = _re.compile(r"^(\s*)(%[\w.]+) = xor <(\d+) x i8> (%[\w.]+), (%[\w.]+|splat \(i8 (-?\d+)\))(.*)$")
_PS_USE = _re.compile(r"%[\w.]+")
_PS_LBL = _re.compile(r"^([\w.]+):")
_NEG_ASM = _re.compile(r"^(\s*)v_cvt_scalef32_pk8_fp8_f32 v\[(\d+):(\d+)\](?: /\*[^*]*\*/)?, "
                       r"v\[(\d+):(\d+)\](?: /\*[^*]*\*/)?, -1\.0(\s*;.*)?$")


def _p8sign(ll):
    kn = [k for k in P8_KERNELS if f"@{k}(" in ll]
    if not kn or "cvt.scalef32.pk8" not in ll:
        return ll
    lines = ll.split("\n")
    blk, cur, uses, defs = {}, "entry", {}, {}
    for i, l in enumerate(lines):
        m = _PS_LBL.match(l)
        if m:
            cur = m.group(1)
        blk[i] = cur
        if " = " in l and l.lstrip().startswith("%"):
            nm, rhs = l.split(" = ", 1)
            defs[nm.strip()] = i
            for u in _PS_USE.findall(rhs):
                uses.setdefault(u, []).append(i)
        else:
            for u in _PS_USE.findall(l):
                uses.setdefault(u, []).append(i)
    st = P8_STATS.setdefault(kn[0], {"x32": 0, "x32v": 0, "neg": 0, "skip": 0})
    cvt = {}
    for i, l in enumerate(lines):
        m = _PS_CVT.match(l)
        if m:
            cvt[m.group(2)] = i
    repl, ins = {}, {}
    nx = nn = nv = 0

    def splat_val(x):
        """the i8 value an operand splats (constant str or SSA name), None if not a splat."""
        m = _PS_SPLATC.match(x)
        if m:
            return m.group(1)
        if x in defs:
            m = _PS_SPLATS.match(lines[defs[x]])
            if m and m.group(2) in defs:
                mi = _PS_INS0.match(lines[defs[m.group(2)]])
                if mi:
                    return mi.group(1)
        return None

    done = set()
    for cvn, ci in list(cvt.items()):
        cu = uses.get(cvn, [])
        if len(cu) == 1:   # whole-vector forms of the constant sign XOR (instcombine may move it through the bitcast)
            l1 = lines[cu[0]]
            m1 = _PS_XW.match(l1)
            tgt = None
            if m1 and cvn in (m1.group(4), m1.group(5)) and {m1.group(4), m1.group(5)} - {cvn} <= {_PS_K32}:
                tgt = (cu[0], m1, "<2 x i32>", cvn)
            else:
                mb = _PS_BC.match(l1)
                if mb and len(uses.get(mb.group(1), [])) == 1:
                    l2 = lines[uses[mb.group(1)][0]]
                    m2 = _PS_XB.match(l2)
                    if m2 and mb.group(1) in (m2.group(4), m2.group(5)) and \
                            {m2.group(4), m2.group(5)} - {mb.group(1)} <= {"splat (i8 -128)"}:
                        tgt = (uses[mb.group(1)][0], m2, "<8 x i8>", mb.group(1))
            if tgt is not None:
                k, mm, ty, src = tgt
                repl[ci] = lines[ci].replace("float 1.000000e+00)", "float -1.000000e+00)")
                repl[k] = f"{mm.group(1)}{mm.group(2)} = or {ty} {src}, zeroinitializer{mm.group(6)}"
                done.add(k)
                nn += 1
                continue
        bcs = [j for j in cu if _PS_BC.match(lines[j]) and _PS_BC.match(lines[j]).group(2) == cvn]
        if len(bcs) != 1:
            continue
        bci = bcs[0]
        bcn = _PS_BC.match(lines[bci]).group(1)
        cons = []    # (consumer line, name, lanes)
        ok_shape = True
        for j in uses.get(bcn, []):
            me, ms = _PS_EX.match(lines[j]), _PS_SH.match(lines[j])
            if me and me.group(2) == bcn:
                cons.append((j, me.group(1), [int(me.group(3))], "i8"))
            elif ms and ms.group(2) == bcn:
                lanes = [int(x.split()[-1]) for x in ms.group(5).split(",")]
                cons.append((j, ms.group(1), lanes, f"<{len(lanes)} x i8>"))
            else:
                ok_shape = False
        if not ok_shape or not cons:
            continue
        ops = []     # (op line, result, consumer, mask value (str), type)
        all_ops = True
        for (j, nm, lanes, ty) in cons:
            for k in uses.get(nm, []):
                mo = _PS_XOR.match(lines[k])
                if not mo or mo.group(3) != ty or nm not in (mo.group(4), mo.group(5)):
                    all_ops = False
                    continue
                other = mo.group(5) if mo.group(4) == nm else mo.group(4)
                v = other if ty == "i8" else splat_val(other)
                ops.append((k, mo.group(2), (j, nm, lanes, ty), v, ty))
        if not ops:
            continue
        lanes_cov = set()
        for o in ops:
            lanes_cov |= set(o[2][2])
        masks = {o[3] for o in ops}
        if all_ops and len(masks) == 1 and masks <= {"-128", "128"} and lanes_cov == set(range(8)) and cu == [bci]:
            repl[ci] = lines[ci].replace("float 1.000000e+00)", "float -1.000000e+00)")
            for (k, r, (j, nm, lanes, ty), v, _) in ops:
                ind = lines[k][:len(lines[k]) - len(lines[k].lstrip())]
                repl[k] = f"{ind}{r} = or {ty} {nm}, " + ("0" if ty == "i8" else "zeroinitializer")
                done.add(k)
            nn += 1
            continue
        same_blk = len({blk[o[0]] for o in ops}) == 1
        if X32_HOOK and all_ops and len(masks) == 1 and None not in masks and lanes_cov == set(range(8)) and same_blk:
            # one XOR of the packed <2 x i32> cast result (2 x v_xor_b32 per 8 values) and the consumers re-extract
            # their lanes from it; the old byte extracts / shuffles become dead
            mval = next(iter(masks))
            first = min(o[0] for o in ops)
            ind = lines[first][:len(lines[first]) - len(lines[first].lstrip())]
            t = f"%p8x{nx}"
            if mval.lstrip("-").isdigit():
                k = (int(mval) & 0xFF) * 0x01010101
                pre, w = [], str(k - (1 << 32) if k >= 1 << 31 else k)
            else:
                pre = [f"{ind}{t}.z = zext i8 {mval} to i32", f"{ind}{t}.w = mul i32 {t}.z, 16843009"]
                w = f"{t}.w"
            ins[first] = pre + [f"{ind}{t}.i = insertelement <2 x i32> poison, i32 {w}, i64 0",
                                f"{ind}{t}.s = shufflevector <2 x i32> {t}.i, <2 x i32> poison, <2 x i32> zeroinitializer",
                                f"{ind}{t}.x = xor <2 x i32> {cvn}, {t}.s",
                                f"{ind}{t}.b = bitcast <2 x i32> {t}.x to <8 x i8>"]
            for (k_, r, (j, nm, lanes, ty), v, _) in ops:
                ind2 = lines[k_][:len(lines[k_]) - len(lines[k_].lstrip())]
                if ty == "i8":
                    repl[k_] = f"{ind2}{r} = extractelement <8 x i8> {t}.b, i64 {lanes[0]}"
                else:
                    ls = ", ".join(f"i32 {x}" for x in lanes)
                    repl[k_] = f"{ind2}{r} = shufflevector <8 x i8> {t}.b, <8 x i8> poison, <{len(lanes)} x i32> <{ls}>"
                done.add(k_)
            nx += 1
        elif ops:
            st["skip"] += 1
    # remaining vector byte XORs (N % 4 == 0): as i32 vectors
    if X32_HOOK:
        for i, l in enumerate(lines):
            if i in done or i in repl:
                continue
            m = _I8XV.match(l)
            if not m or int(m.group(3)) % 4:
                continue
            ind, r, w, a, b, cb, tail = m.groups()
            w = int(w)
            t = f"%p8v{nv}"
            vt = "i32" if w == 4 else f"<{w // 4} x i32>"
            pre = [f"{ind}{t}.a = bitcast <{w} x i8> {a} to {vt}{tail}"]
            if cb is not None:
                k = (int(cb) & 0xFF) * 0x01010101
                k = k - (1 << 32) if k >= 1 << 31 else k
                kk = f"{k}" if w == 4 else f"splat (i32 {k})"
            else:
                pre.append(f"{ind}{t}.m = bitcast <{w} x i8> {b} to {vt}{tail}")
                kk = f"{t}.m"
            pre.append(f"{ind}{t}.r = xor {vt} {t}.a, {kk}{tail}")
            ins[i] = ins.get(i, []) + pre
            repl[i] = f"{ind}{r} = bitcast {vt} {t}.r to <{w} x i8>{tail}"
            nv += 1
    nsb = 0
    for i, l in enumerate(lines):
        m = _PS_SBM.match(l)
        if m:
            repl[i] = f"{m.group(1)}call void @llvm.amdgcn.sched.barrier(i32 0)" + \
                (f"\n{m.group(1)}{m.group(2)} = add i32 {m.group(3)}, 0" if m.group(2) else "")
            nsb += 1
    if nsb and "declare void @llvm.amdgcn.sched.barrier" not in ll:
        lines.append("declare void @llvm.amdgcn.sched.barrier(i32 immarg)")
    st["sb"] = st.get("sb", 0) + nsb
    if not (nx or nn or nv or nsb):
        return ll
    out = []
    for i, l in enumerate(lines):
        if i in ins:
            out.extend(ins[i])
        out.append(repl.get(i, l))
    st["x32"] += nx
    st["x32v"] += nv
    st["neg"] += nn
    _NEG_PENDING[kn[0]] = _NEG_PENDING.get(kn[0], 0) + nn
    res = "\n".join(out)
    if _xbrk(kn[0]):
        res = _xbr(res, kn[0])
    return res


_NEG_PENDING = {}

# XBR (per kernel, register_kernels): each group of x32 sign XORs that share one mask `select i1 %c, i8 -128, i8 0`
# (the step's dynamic tile sign) becomes a uniform branch on %c: the group's casts are re-emitted in two blocks, one
# with the NEG-marked cast (scale -1.0 -> _negasm NEG bit) and one plain, joined by phis that replace the XOR results.
# No sign VALU, no loop copy. The original numbered cast lines stay as dead `freeze zeroinitializer` (LLVM IR
# numbering).
XBR_MODE = {}


def _xbrk(kname):
    return XBR_MODE.get(kname, 0)


_XB_X = _re.compile(r"^(\s*)(%p8x\d+)\.x = xor <2 x i32> (%[\w.]+), (%p8x\d+)\.s$")
_XB_Z = _re.compile(r"^\s*(%p8x\d+)\.z = zext i8 (%[\w.]+) to i32$")
_XB_SEL = _re.compile(r"^\s*(%[\w.]+) = select i1 (%[\w.]+), i8 -128, i8 0\b")
_XB_TERM = _re.compile(r"^\s*(br|ret|switch|unreachable)\b")
_XB_PURE = _re.compile(r"^\s*%[\w.]+ = (bitcast|shufflevector|extractelement|insertelement|xor|zext|mul|select|fcmp|"
                       r"icmp|freeze|or|and)\b")


XBR_SKIP = []
_XB_PHI_IN = _re.compile(r"\[ ([^\[\]]+?), %([\w.]+) \]")


def _xbr(ll, kname):
    st = P8_STATS.setdefault(kname, {})
    nb = 0
    tried = set()
    while True:
        lines = ll.split("\n")
        blk, lbl_line, defs, uses = {}, {}, {}, {}
        cur = None
        for i, l in enumerate(lines):
            m = _PS_LBL.match(l)
            if m:
                cur = m.group(1)
                lbl_line[cur] = i
            elif l.startswith("define "):
                cur = None
            blk[i] = cur
            if " = " in l and l.lstrip().startswith("%"):
                nm, rhs = l.split(" = ", 1)
                defs[nm.strip()] = i
                for u in _PS_USE.findall(rhs):
                    uses.setdefault(u, []).append(i)
            else:
                for u in _PS_USE.findall(l):
                    uses.setdefault(u, []).append(i)
        memo = {}

        def dead(i):
            """line i defines a pure value whose every (transitive) user is pure and unused."""
            if i in memo:
                return memo[i]
            memo[i] = False
            l = lines[i]
            if not _XB_PURE.match(l):
                return False
            nm = l.split(" = ", 1)[0].strip()
            memo[i] = all(dead(j) for j in uses.get(nm, []))
            return memo[i]

        groups = {}
        for i, l in enumerate(lines):
            m = _XB_X.match(l)
            if not m or m.group(2) != m.group(4) or blk[i] is None:
                continue
            zi = defs.get(m.group(2) + ".z")
            mz = _XB_Z.match(lines[zi]) if zi is not None else None
            if mz is None:
                continue
            groups.setdefault((blk[i], mz.group(2)), []).append((zi, i, m.group(2), m.group(3)))
        done = False
        nper = {}
        for (b, mask) in groups:
            nper[b] = nper.get(b, 0) + 1
        for (b, mask), mem in groups.items():
            if (b, mask, len(mem)) in tried:
                continue
            tried.add((b, mask, len(mem)))
            si = defs.get(mask)
            ms = _XB_SEL.match(lines[si]) if si is not None else None
            if ms is None:
                continue
            cond = ms.group(2)
            P = min(z for z, _, _, _ in mem)
            ok = si < P and defs.get(cond, -1) < P
            cv = []
            for (z, xi, a, c) in mem:
                ci = defs.get(c)
                mc = _PS_CVT.match(lines[ci]) if ci is not None else None
                if mc is None or blk[ci] != b or ci >= P or defs.get(mc.group(3), -1) >= P:
                    ok = False
                    break
                if any(j != xi and not dead(j) for j in uses.get(c, [])):
                    ok = False
                    break
                cv.append((ci, mc, a))
            if not ok:
                XBR_SKIP.append((b, "group checks (order / uses)", mask, len(mem)))
                continue
            T = next((j for j in range(P, len(lines)) if _XB_TERM.match(lines[j]) or _PS_LBL.match(lines[j])), None)
            if T is None or not _XB_TERM.match(lines[T]):
                continue
            succ = set(_re.findall(r"label (%[\w.]+)", lines[T]))
            ind = lines[P][:len(lines[P]) - len(lines[P].lstrip())]
            t = f"xbrb{nb}"
            new_n, new_p, phis = [], [], []
            for k, (ci, mc, a) in enumerate(cv):
                new_n.append(f"{ind}%{t}.n{k} = tail call <2 x i32> @llvm.amdgcn.cvt.scalef32.pk8.fp8.f32(<8 x float> "
                             f"{mc.group(3)}, float -1.000000e+00)")
                new_p.append(f"{ind}%{t}.p{k} = tail call <2 x i32> @llvm.amdgcn.cvt.scalef32.pk8.fp8.f32(<8 x float> "
                             f"{mc.group(3)}, float 1.000000e+00)")
                phis.append(f"{ind}{a}.x = phi <2 x i32> [ %{t}.n{k}, %{t}.n ], [ %{t}.p{k}, %{t}.p ]")
            block = ([f"{ind}br i1 {cond}, label %{t}.n, label %{t}.p", "", f"{t}.n:"] + new_n +
                     [f"{ind}br label %{t}.j", "", f"{t}.p:"] + new_p + [f"{ind}br label %{t}.j", "", f"{t}.j:"] + phis)
            drop = set()
            for (z, xi, a, c) in mem:
                drop.add(xi)
                for sfx in (".z", ".w", ".i", ".s"):
                    if a + sfx in defs:
                        drop.add(defs[a + sfx])
            cvl = {ci for ci, _, _ in cv}
            out = []
            # successor phis: incoming from block b now come from the join block
            succ_blocks = {x[1:] for x in succ}
            in_phi_of = None
            for i, l in enumerate(lines):
                if i == P:
                    out.extend(block)
                if i in drop:
                    continue
                if i in cvl:
                    nm = l.split(" = ", 1)[0]
                    out.append(f"{nm} = freeze <2 x i32> zeroinitializer")
                    continue
                if blk[i] in succ_blocks and l.lstrip().startswith("%") and " = phi " in l and \
                        (blk[i] != b or i < P):
                    l = l.replace(f", %{b} ]", f", %{t}.j ]")
                out.append(l)
            ll = "\n".join(out)
            nb += 1
            st["xbr_casts"] = st.get("xbr_casts", 0) + len(cv)
            _NEG_PENDING[kname] = _NEG_PENDING.get(kname, 0) + len(cv)
            done = True
            break
        if not done:
            break
    st["xbr"] = st.get("xbr", 0) + nb
    return ll



def _negasm(asm):
    kn = [k for k in P8_KERNELS if f"\n{k}:" in asm]
    if not kn:
        return asm
    want = _NEG_PENDING.pop(kn[0], 0)
    out, n = [], 0
    for l in asm.split("\n"):
        m = _NEG_ASM.match(l)
        if m:
            d, d1, s, s1 = (int(m.group(k)) for k in (2, 3, 4, 5))
            assert d1 == d + 1 and s1 == s + 7 and d < 256 and s < 256, l
            w0 = 0xD6C30000 | d
            w1 = (256 + s) | (242 << 9) | (128 << 18) | (1 << 29)
            out.append(f"{m.group(1)}.long 0x{w0:08x}   ; v_cvt_scalef32_pk8_fp8_f32 v[{d}:{d1}], -v[{s}:{s1}], 1.0 (neg)")
            out.append(f"{m.group(1)}.long 0x{w1:08x}")
            n += 1
            continue
        out.append(l)
    if n != want:
        raise RuntimeError(f"FP8 attention _negasm: {kn[0]}: {n} marked casts in the ISA, {want} marked in the LLIR")
    st = P8_STATS.setdefault(kn[0], {"x32": 0, "neg": 0, "skip": 0})
    st["neg_asm"] = st.get("neg_asm", 0) + n
    return "\n".join(out)



# ----------------------------------------------------------------------------------------------
# hook registration (primus_turbo.triton_stage_hooks)
# ----------------------------------------------------------------------------------------------
def register_kernels(fold=(), p8=(), xbr=None):
    """Kernel module entry: the kernel names whose LLIR the C-negate fold (fold) and the P8 sign hooks (p8) rewrite,
    and the per-kernel XBR mode (xbr: {name: 0 | 1}). Call before the kernels compile; the hooks are installed once
    (named after the hook configuration, which enters Triton's cache key)."""
    FOLD_KERNELS.update(fold)
    P8_KERNELS.update(p8)
    for k, m in (xbr or {}).items():
        if m not in (0, 1):
            raise ValueError(f"FP8 attention: XBR mode {m} for {k} (0 or 1)")
        XBR_MODE[k] = m
    _install()


def _tag():
    xb = ",".join(f"{k}={XBR_MODE[k]}" for k in sorted(XBR_MODE) if XBR_MODE[k])
    ks = ",".join(sorted(FOLD_KERNELS | P8_KERNELS))
    return f"x32{int(X32_HOOK)}_xbr[{xb}]_k{zlib.crc32(ks.encode()):08x}"


_INSTALLED = {}


def _llir(src):
    return _p8sign(_fold(src))


def _install():
    from primus_turbo import triton_stage_hooks as hooks

    tag = _tag()
    if _INSTALLED.get("tag") == tag:
        return
    old = _INSTALLED.get("names")
    if old is not None:   # a later register_kernels() call changed the configuration: replace the named transforms
        hooks._LLIR.pop(old[0], None)
        hooks._AMDGCN.pop(old[1], None)
    names = (f"fp8_attn_signs_v1_{tag}", f"fp8_attn_negasm_v1_{tag}")
    hooks.register_llir(names[0], _llir)
    hooks.register_amdgcn(names[1], _negasm)
    _INSTALLED.update(tag=tag, names=names)
