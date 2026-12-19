###############################################################################
# Sign schemes for the gfx1250 FP8/MXFP8 GEMMs (numerics-validation instrumentation): random operand signs and
# sign alternation along K, undone exactly on the output.
#
# NUMBUG_SCHEME:
#   s2  Scheme 2: per FP8 GEMM call C = A . B^T (A [M,K], B [N,K], quantized) fresh random signs r_m (rows of A)
#       and r_n (rows of B) are XORed into the FP8 sign bits (exact; MX scales untouched), the GEMM runs unchanged,
#       C is multiplied by r_m r_n^T (XOR of the output sign bit: exact). Signs only on M / N, never on K.
#   s1  Scheme 1: sigma(k) = (-1)^(k//128) XORed into A along K, the C-negate bit set on every 16x16x128 WMMA of the
#       kernel (acc_b = A_b.B_b - acc_{b-1}), output sign (-1)^(nblocks-1) (per group for the variable-K wgrad).
#   s3  Scheme 3 = s1 + s2.
#   s4  Scheme 4 = s1 + a random sign sigma per output tile of the kernel (one value per program tile, dense; per
#       (group, tile m, tile n), grouped): the tile computes sigma * S1(sigma * A, B). Applied in the GEMM main loop
#       only (no operand presigning, the quantizers write unsigned operands): the kernel runs Scheme 1's alternation
#       on A in registers, with its phase shifted on sigma = -1 tiles (XOR the even 128-K blocks instead of the odd
#       ones = S1(-A)), and XORs glob ^ sigma into the output sign. Dense dsv4up / split: one main loop whose A mask
#       of 128-K block k is the wave-uniform parity(k) ^ sigma (dsv4s: two copies of its loop behind one uniform
#       branch). sigma = hash of the canonical tile coordinates under key(call, "A") ^ a device-resident seed
#       (dseed(); renewed by set_iteration), so a replayed CUDA graph draws new signs when the seed changes. Always
#       fused (NUMBUG_S3_FUSED is implied). PRIMUS_TURBO_S4_SIGN=hash: sigma = hash of the tile coordinates under the
#       tile's content key instead (operand words + GEMM role, no step / call / rank / device seed; see S4_SIGN).
# Every FP8 GEMM of the model runs on a Triton / Gluon kernel with one 16x16x128 WMMA per K step and output chain
# (dense: Gluon dsv4up; grouped MoE fwd / dgrad: Triton _grouped_mxfp8_persistent_gemm_kernel; grouped wgrad: Triton
# _grouped_mxfp8_variable_k_gemm_kernel), so all three schemes apply to all of them.
# Signs: counter-based hash of (seed, iteration, call index within the iteration, side A/B, row index); the call
# index enumerates (layer, fwd/dgrad/wgrad, micro-batch) in execution order.
#
# Verification hooks (all cheap unless a log / probe step is active):
#   guard(): every FP8 GEMM kernel entry raises unless reached through an instrumented wrapper (COUNT mode);
#   set_type(): the dense ops declare fwd / dgrad / wgrad before each gemm_nt (missing -> raise);
#   record(): per-call log (type, backend, M N K, scheme applied, sign-vector length / hash / fraction +1) on
#             log steps; check_step() validates it against the model's expected GEMM list;
#   probe: on probe steps the first dense fwd, dense dgrad and grouped wgrad are re-run on a 256-row subset as plain
#          and as the active scheme and compared with the FP64 exact product of the dequantized operands.
###############################################################################
import hashlib
import math
import os
import re as _re
import zlib

import torch
import triton
import triton.language as tl

SCHEME = os.environ.get("NUMBUG_SCHEME", "s2" if os.environ.get("NUMBUG_S2", "0") == "1" else "")
if SCHEME not in ("", "s1", "s2", "s3", "s4"):  # explicit raises (not assert) throughout: python -O keeps them
    raise ValueError(f"NUMBUG_SCHEME={SCHEME!r}: expected s1, s2, s3 or s4 (lower case), or unset for plain")
ON = SCHEME != ""
DENSE_ROWS = SCHEME in ("s2", "s3")  # random row signs r_m, r_n
DENSE_ALT = SCHEME in ("s1", "s3", "s4")   # sigma(k//128) on A + C-neg on every WMMA
TILE = SCHEME == "s4"                # Scheme 4: random sign per kernel output tile, in the GEMM main loop
# NUMBUG_S4_GRAN: granularity of the Scheme 4 sign sigma (main-loop method in every mode).
#   tile (default): one sigma per program tile, keyed by the tile coordinates (NB_TS=1);
#   call: one sigma per GEMM launch (the kernels' NB_TS=3: sigma from the launch key and the device seed only);
#   step: one sigma per training step for every Scheme 4 GEMM (NB_TS=3 under the call-independent key ts_key(.)).
# call / step: dense dsv4up / dsv4up_split / dsv4s only; the grouped kernels raise (tile only).
GRAN = os.environ.get("NUMBUG_S4_GRAN", "tile")
if GRAN not in ("tile", "call", "step"):
    raise ValueError(f"NUMBUG_S4_GRAN={GRAN!r}: expected tile, call or step")
TS_MODE = 1 if GRAN == "tile" else 3
# PRIMUS_TURBO_S4_SIGN: where the Scheme 4 tile sign sigma comes from (tile granularity in both modes).
#   seed (default): bit 0 of fmix32(key(call, "A") ^ dseed(step) ^ h(g, tm, tn)): a function of NUMBUG_SEED, the step
#         (set_iteration), the GEMM's call index in the step, the DP rank and the tile coordinates.
#   hash: bit 0 of fmix32(content_key ^ h(g, tm, tn)); content_key = role_key(fwd / dgrad / wgrad) folded in-kernel by
#         chained fmix32 with 16 int32 words of the tile's own operands: 4 each from its first A row, the A scale row
#         over it, its first B row and that B scale row (content_key_ref). No step, call counter, rank or device seed:
#         a GEMM output is a function of its operand bytes, its role and the tile map only, so the same inputs give the
#         same bits in any call order, in an activation recompute, in a CUDA-graph replay, on any rank and after a
#         resume. sigma still changes from step to step because every GEMM has an activation-side operand. set_iteration
#         is not needed for the signs (it is still the step boundary for the logs). NUMBUG_S4_GRAN=tile only.
S4_SIGN = os.environ.get("PRIMUS_TURBO_S4_SIGN", "seed").lower()
if S4_SIGN not in ("seed", "hash"):
    raise ValueError(f"PRIMUS_TURBO_S4_SIGN={S4_SIGN!r}: expected seed (step seed, default) or hash (content hash)")
if S4_SIGN == "hash" and GRAN != "tile":
    raise ValueError(f"PRIMUS_TURBO_S4_SIGN=hash needs NUMBUG_S4_GRAN=tile (got {GRAN})")
HASH = TILE and S4_SIGN == "hash"
ROLES = ("fwd", "dgrad", "wgrad")
# NUMBUG_S4_XPOST=1: the grouped Scheme 4 kernels (persistent fwd / dgrad, variable-K wgrad) leave the operands unsigned
# at their global loads (direct-to-LDS async copies as in plain) and TTGIR / LLVM IR hooks XOR one dot-operand fragment
# after its LDS read with the same K-block sign (nb_xpost.py; bit-identical).
# NUMBUG_S4_XPOST=1|a (A fragment) | b (B fragment); NUMBUG_S4_XPOST_VK=a|b: variable-K LHS / RHS fragment.
# Default: on under NUMBUG_SCHEME=s4 (the load-site XOR costs ~10% end to end), off otherwise (no hook installed).
XPOST_MODE = os.environ.get("NUMBUG_S4_XPOST", "1" if SCHEME == "s4" else "0").lower()
if XPOST_MODE not in ("", "0", "1", "a", "b"):
    raise ValueError(f"NUMBUG_S4_XPOST={XPOST_MODE!r}: expected 0 (off), 1 / a (A fragment) or b (B fragment)")
XPOST_VK = os.environ.get("NUMBUG_S4_XPOST_VK", "a").lower()
if XPOST_VK not in ("a", "b"):
    raise ValueError(f"NUMBUG_S4_XPOST_VK={XPOST_VK!r}: expected a (LHS fragment) or b (RHS fragment)")
XPOST = XPOST_MODE not in ("", "0")  # Scheme 4 (ts) launches only
# Kernel name of the NB_XPOST=1 grouped launch in flight (set by fused_kernel_args, cleared by launch_hit and the
# launchers' finally): its TTGIR compile must be rewritten by the nb_xpost hook, else the compile fails (fail closed).
# Under XPOST this is the nb_xpost.EXPECT list itself.
XPOST_EXPECT = [None]
GROUPED_ROWS = DENSE_ROWS
GROUPED_ALT = DENSE_ALT
P = 128                              # alternation period = K of one v_wmma_scale_f32_16x16x128_f8f6f4
COUNT = os.environ.get("NUMBUG_COUNT", "0") == "1" or ON
SEED = int(os.environ.get("NUMBUG_SEED", "0"))
# Negative controls (NUMBUG_NEG_*) deliberately break the schemes (fixed signs, no output unsign, no epilogue sign) so
# that the unit tests can show their checks catch it. Outside a test (NUMBUG_TEST_MODE=1) any of them is an error.
TEST_MODE = os.environ.get("NUMBUG_TEST_MODE", "0") == "1"
_NEG_SET = sorted(k for k, v in os.environ.items() if k.startswith("NUMBUG_NEG_") and v not in ("", "0"))
if _NEG_SET and not TEST_MODE:
    raise RuntimeError(f"numbug: negative-control flags {', '.join(_NEG_SET)} break the sign schemes on purpose and "
                       "are for unit tests only; unset them, or set NUMBUG_TEST_MODE=1 in a test")
FIXED_SIGNS =os.environ.get("NUMBUG_NEG_FIXED_SIGNS", "0") == "1"  # negative control only (unit test)
M32 = 0xFFFFFFFF
# NUMBUG_S3_FUSED=1: same scheme, same sign draws, but every sign is applied inside the GEMM kernels (A / B rows and
# sigma(k // 128) XORed into the FP8 sign bits in registers after the load, the output sign XORed into the stored
# bits in the epilogue, hash bits computed in-kernel). No flip_rows / unsign_ / pad_row_map / wgrad_gglob launches.
# Production fused path (default): operand signs written by the producing quantizers (see "fused S3: producer-side
# operand signs" below), kernels run with NB_OPS=0 (epilogue output sign only); NUMBUG_S3_INKERNEL=1 signs operands
# that arrive unsigned inside the GEMM instead (slow: spills). Bit-identical to the unfused path; the unfused path stays the reference (NUMBUG_S3_FUSED unset).
FUSED = os.environ.get("NUMBUG_S3_FUSED", "0") == "1" or TILE  # Scheme 4 exists only in the kernels
INKERNEL = os.environ.get("NUMBUG_S3_INKERNEL", "0") == "1"  # fused: sign un-presigned operands inside the GEMM (slow)
if FUSED and SCHEME not in ("s1", "s2", "s3", "s4"):
    raise ValueError("NUMBUG_S3_FUSED=1 needs NUMBUG_SCHEME=s1|s2|s3|s4")


def producer() -> bool:
    """The quantizers write the operand signs (fused S1 / S2 / S3; Scheme 4: never, the kernels apply all signs).
    Read at call time (tests switch FUSED at run time)."""
    return FUSED and not TILE


# ------------------------------------------------------------------ optional output perturbation for sensitivity tests (s3 only)
# NUMBUG_INJECT=k (float, 0 = off): after the s3 output is unsigned, every FP8 GEMM output C (dense + grouped,
# fwd / dgrad / wgrad, train + eval) becomes  SR_out( C - k * gamma[gemm][pass] * (|A| . |B|^T) ).
# |A| . |B|^T: same kernel and output dtype as the training GEMM (plain compile, i.e. the plain-arm kernel), on copies
# of the FP8 operands with the sign bit cleared (AND 0x7F), same scales / group layout. The perturbation is far below
# one bf16 ulp, so it is applied in fp32 and rounded back to bf16 with stochastic rounding (unbiased: E[out] =
# C + perturbation); the SR bits come from a counter hash keyed by (seed, iteration, injection call index) with its
# own counter -- no torch RNG, s3's sign call counter untouched, so s3's sign draws are unchanged.
# (A first version ran the GEMMs with fp32 outputs; it hung the GPU after 85 steps -> only kernel configs that the
# plain / s3 arms already run are used now.)  gamma: JSON {"qkv": {"fwd": g, "dgrad": g, "wgrad": g}, "proj": ...,
# "fc1": ..., "fc2": ...} at NUMBUG_INJECT_GAMMA.
INJ = float(os.environ.get("NUMBUG_INJECT", "0"))
GAMMA = {}
if INJ != 0.0:
    import json as _json

    if SCHEME != "s3":
        raise ValueError(f"NUMBUG_INJECT needs NUMBUG_SCHEME=s3 (got {SCHEME!r})")
    with open(os.environ["NUMBUG_INJECT_GAMMA"]) as _f:
        GAMMA = {g: {p: float(v) for p, v in d.items()} for g, d in _json.load(_f).items() if g in ("qkv", "proj", "fc1", "fc2")}
    for _g in ("qkv", "proj", "fc1", "fc2"):
        for _p in ("fwd", "dgrad", "wgrad"):
            if _p not in GAMMA.get(_g, {}):
                raise ValueError(f"NUMBUG_INJECT_GAMMA: gamma missing for {_g} / {_p}")
    print(f"[numbug] INJECT k={INJ} gamma={GAMMA}", flush=True)
INJ_STATS = {"calls": 0}


def abs8(x8: torch.Tensor) -> torch.Tensor:
    """New tensor: FP8 x8 with every sign bit cleared (AND 0x7F per byte; exact |x|)."""
    if not (x8.element_size() == 1 and x8.is_contiguous()):
        raise RuntimeError(f"numbug abs8: needs a contiguous 1-byte tensor, got {x8.dtype} {tuple(x8.shape)} "
                           f"{tuple(x8.stride())}")
    return (x8.view(torch.uint8) & 0x7F).view(x8.dtype)


@triton.jit
def _inj_sr_kernel(out_ptr, abs_ptr, n, alpha, key, BLOCK: tl.constexpr):
    """out (bf16, in place) = SR_bf16(float(out) - alpha * float(abs)); SR bits = 16-bit counter hash of (key, index)."""
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    o = tl.load(out_ptr + offs, mask=m, other=0.0).to(tl.float32)
    ab = tl.load(abs_ptr + offs, mask=m, other=0.0).to(tl.float32)
    v = o - alpha * ab
    x = (offs & 0xFFFFFFFF).to(tl.uint32) + key.to(tl.uint32)
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = (x >> 16) ^ x
    r = x & 0xFFFF
    bits = v.to(tl.uint32, bitcast=True)
    bits = (bits + r) & 0xFFFF0000  # add uniform [0, 2^16) to the magnitude bits, truncate: unbiased SR to bf16
    res = bits.to(tl.float32, bitcast=True).to(tl.bfloat16)  # exact (low 16 bits are zero)
    tl.store(out_ptr + offs, res, mask=m)


def inject_(out: torch.Tensor, ab: torch.Tensor, gname: str, gtype: str) -> torch.Tensor:
    """out (bf16) <- SR(out + perturbation(k, gamma, ab)), in place; ab in the same shape / dtype as out."""
    if not (out.dtype == torch.bfloat16 and ab.dtype == torch.bfloat16 and out.shape == ab.shape):
        raise RuntimeError(f"numbug inject_: needs two bf16 tensors of one shape, got {out.dtype} {tuple(out.shape)} / "
                           f"{ab.dtype} {tuple(ab.shape)}")
    c = _state["icall"]
    _state["icall"] = c + 1
    k = (zlib.crc32(f"{SEED}/{_state['it']}/{c}/inject".encode()) * 0x9E3779B1) & M32
    o = out if out.is_contiguous() else out.contiguous()
    a = ab.contiguous()
    n = o.numel()
    if n:
        BLOCK = 4096
        _inj_sr_kernel[(triton.cdiv(n, BLOCK),)](o, a, n, INJ * GAMMA[gname][gtype], k, BLOCK=BLOCK, num_warps=8)
    if o is not out:
        out.copy_(o)
    INJ_STATS["calls"] += 1
    return out


def dense_gemm_inj(raw_fn, a, b, ap, bp, out_dtype, c, gtype, gname, out=None):
    """dense_gemm (s3, unchanged) followed by the injection; |A||B|^T on the plain kernel, same output dtype."""
    res = dense_gemm(raw_fn, a, b, ap, bp, out_dtype, c, out=out)
    with raw():
        ab = raw_fn(abs8(a), abs8(b), ap, bp, res.dtype)
    inject_(res, ab, gname, gtype)
    return res


_state = {"it": 0, "call": 0, "icall": 0}
counts = {}  # (kind, shapes) -> calls in the current iteration
CNEG_NOW = False     # set around dsv4up launches that must use the C-neg compile
_CNEG_COMPILING = 0
LOG = {"on": False, "calls": [], "attn": []}
PROBE = {"on": False, "done": set(), "out": []}


def set_iteration(it: int):
    _state["bwd_seen"] = False
    _WK.clear()
    _CT.clear()
    _state["fpos"], _state["phase"], _state["last_wpos"], _state["mb_start"] = 0, "fwd", None, 0
    _state.pop("dgrad_wpos", None)
    _WSTASH.clear()
    _DMB["start"], _DMB["bwd"] = 0, False
    if PRE_STATS["miss"] or PRE_STATS["fallback"]:
        print(f"[numbug] fused-S3 producer signs, step {_state['it']}: {dict(PRE_STATS)}", flush=True)
    for _k in PRE_STATS:
        PRE_STATS[_k] = 0
    _state["it"] = int(it)
    _state["it_set"] = True
    _KC.clear()
    if TILE and not HASH:  # (hash signs: no device seed)
        if torch.cuda.is_available():  # create the seed tensor here, outside any CUDA graph capture: created inside
            dseed("cuda")              # one, the capture would record its initializing fill and replays would undo set_dseed
        set_dseed(dseed_value(int(it)))
    if TILE:
        _S4F["it"], _S4F["n"] = int(it), 0  # seed freshness: launches counted from here (_s4_launch)
    _state["call"] = 0
    _state["icall"] = 0
    counts.clear()
    LOG["calls"] = []
    LOG["attn"] = []
    PROBE["done"] = set()
    _pos.clear()


def note(kind, *shapes):
    if COUNT:
        k = (kind,) + tuple(tuple(s) for s in shapes)
        counts[k] = counts.get(k, 0) + 1


def next_call() -> int:
    if _DPW[0]:
        _dp_rank_check()
    c = _state["call"]
    _state["call"] = c + 1
    return c


def peek_call() -> int:
    return _state["call"]


WKEY_STEP = os.environ.get("NUMBUG_S3_WKEY", "step") == "step"
_WK = {}  # call index -> weight-side ("B") key of a fwd / dgrad call (WKEY_STEP)
_CT = {}  # call index -> fwd / dgrad / wgrad (registered calls of this iteration)
DPKEY = os.environ.get("NUMBUG_S3_DPKEY", "1") == "1"
DP_RANK = [int(os.environ.get("NUMBUG_DP_RANK", "0"))]  # data-parallel rank (set by the Primus numerics-validation patch)


def set_dp_rank(r: int):
    DP_RANK[0] = int(r)
    _DPW[0] = False


# Scheme 2/3/4 fold the DP rank into the activation-side keys (DPKEY), so that data-parallel replicas draw independent
# signs. In a multi-process run that never set it (set_dp_rank / NUMBUG_DP_RANK) every replica uses the rank-0 keys:
# warn once at the first sign-scheme GEMM. Not an error: with tensor / expert parallelism only, the ranks share one DP
# rank and the rank-free keys are right.
_DPW = [SCHEME in ("s2", "s3", "s4") and DPKEY and "NUMBUG_DP_RANK" not in os.environ]


def _dp_rank_check():
    _DPW[0] = False
    dist = getattr(torch, "distributed", None)
    if dist is not None and dist.is_available() and dist.is_initialized():
        ws = dist.get_world_size()
    else:
        ws = int(os.environ.get("WORLD_SIZE", "1") or 1)
    if ws > 1:
        import warnings

        warnings.warn(f"numbug Scheme {SCHEME[1]}: world size {ws} but the DP rank was never set "
                      "(scheme2.set_dp_rank / NUMBUG_DP_RANK); every data-parallel replica draws the same activation "
                      "signs", stacklevel=3)


_KC = {}  # memo of key() / wkey() (keyed by iteration too; cleared in set_iteration)


def wkey(wpos: int, pas: str) -> int:
    """Weight-side key of the GEMM at forward position wpos of its micro-batch, pass fwd / dgrad (WKEY_STEP)."""
    it = 0 if FIXED_SIGNS else _state["it"]
    ck = ("w", it, wpos, pas)
    k = _KC.get(ck)
    if k is None:
        k = _KC[ck] = (zlib.crc32(f"{SEED}/{it}/w{wpos}/{pas}/B".encode()) * 0x9E3779B1) & M32
    return k


def peek_wpos() -> int:
    """Forward position the next forward GEMM gets (0 after a backward: new micro-batch)."""
    return 0 if _state.get("phase") == "bwd" else _state.get("fpos", 0)


def peek_mb_start() -> int:
    """Start call of the micro-batch the next forward GEMM belongs to."""
    return _state["call"] if _state.get("phase") == "bwd" else _state.get("mb_start", 0)


def set_dgrad_wpos(p):
    """Forward position of the GEMM whose dgrad is the next dense dgrad call (from the autograd ctx)."""
    _state["dgrad_wpos"] = p


def reg_call(c: int, gtype: str, wpos=None):
    """Register call c (type fwd / dgrad / wgrad) for the weight-key policy; returns the forward position (fwd, dgrad)."""
    _CT[c] = gtype
    if gtype == "fwd":
        p = peek_wpos()
        if _state.get("phase") == "bwd":
            _state["mb_start"] = c
        _state["phase"], _state["fpos"], _state["last_wpos"] = "fwd", p + 1, p
        if WKEY_STEP:
            _WK[c] = wkey(p, "fwd")
        return p
    if gtype == "dgrad":
        p = _state.pop("dgrad_wpos", None) if wpos is None else wpos
        if p is not None and WKEY_STEP:
            _WK[c] = wkey(p, "dgrad")
        return p
    return None


def fwd_bkeys(c0, pr, R):
    """Forward-time weight keys for the producer: (row copy key, colwise (dgrad B) key, colwise hash flag)."""
    if WKEY_STEP:
        p = peek_wpos()
        return wkey(p, "fwd"), wkey(p, "dgrad"), bool(R)
    return key(c0, "B", weight=True), (key(pr[0], "B", weight=True) if pr else None), bool(R and pr)


def key(call: int, side: str, weight=None) -> int:
    """Sign key of operand side A / B of GEMM call `call`. weight (default: B side of a registered fwd / dgrad call):
    weight-side key, rank-independent (WKEY_STEP: per step and forward position); activation-side keys carry the DP
    rank (DPKEY; rank 0 = the rank-free key)."""
    if weight is None:
        weight = side == "B" and _CT.get(call) in ("fwd", "dgrad")
    if weight and WKEY_STEP:
        k = _WK.get(call)
        if k is not None:
            return k
    r = DP_RANK[0] if (DPKEY and not weight) else 0
    it = 0 if FIXED_SIGNS else _state["it"]
    ck = (it, call, side, r)
    k = _KC.get(ck)
    if k is None:
        sfx = f"/dp{r}" if r else ""
        k = _KC[ck] = (zlib.crc32(f"{SEED}/{it}/{call}/{side}{sfx}".encode()) * 0x9E3779B1) & M32
    return k


def ts_key(call: int) -> int:
    """Scheme 4 sigma key of GEMM call `call` (XORed with the device seed in-kernel): key(call, "A"); in step mode
    (NUMBUG_S4_GRAN=step) the call-independent key(-1, "A") (per step and DP rank), so every GEMM of a step draws
    the same sigma."""
    return key(-1 if GRAN == "step" else call, "A")


def bits(n: int, call: int, side: str, device) -> torch.Tensor:
    """Reference (torch) version of the in-kernel hash: n bits (int64 0/1), 1 = negate."""
    return bits_k(n, key(call, side), device)


def bits_k(n, k, device):
    x = (torch.arange(n, device=device, dtype=torch.int64) + k) & M32
    for _ in range(2):
        x = (((x >> 16) ^ x) * 0x45D9F3B) & M32
    x = (x >> 16) ^ x
    return x & 1


# ------------------------------------------------------------------ Scheme 4: tile signs, device seed
_DSEED = {}  # device -> int32 [1] tensor read by the Scheme 4 kernels (nb_seed_ptr)


def dseed_value(it: int) -> int:
    """Device seed of iteration it (int32 bits)."""
    return i32(zlib.crc32(f"{SEED}/{0 if FIXED_SIGNS else it}/dseed".encode()) * 0x9E3779B1)


def dseed(device) -> torch.Tensor:
    """The int32 [1] device seed tensor of `device` (created on first use with the current iteration's value). Its
    value is rewritten in place (set_iteration / set_dseed), never reallocated: a captured graph keeps reading it."""
    d = torch.device(device)
    if d.index is None:
        d = torch.device(d.type, torch.cuda.current_device())
    t = _DSEED.get(d)
    if t is None:
        _no_capture("creating the Scheme 4 device seed")
        t = _DSEED[d] = torch.full((1,), _state.get("dseed", dseed_value(0)), dtype=torch.int32, device=d)
    return t


def _no_capture(what):
    """Raise inside a CUDA graph capture: a captured seed fill would be replayed, resetting the seed of every replay
    to the capture-time value (and a seed tensor created there would be initialized by the graph only)."""
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"numbug Scheme 4: {what} inside a CUDA graph capture; call scheme2.set_iteration(step) "
                           "outside the captured region (once before the first capture, then before each replay)")


def set_dseed(v: int):
    """Write the device seed v (int32 bits) on every device (stream-ordered fill, outside any captured graph)."""
    if _DSEED:
        _no_capture("writing the Scheme 4 device seed (set_iteration / set_dseed)")
    _state["dseed"] = i32(v)
    for t in _DSEED.values():
        t.fill_(_state["dseed"])


# Seed freshness (host counter, Scheme 4 only). Every Scheme 4 launch prepared on the host (dense_nb, fused_kernel_args)
# counts one; set_iteration() records the step and resets the count. A launch before the first set_iteration() raises
# (the device seed would be the import-time value of every run), and so does a launch after more than
# NUMBUG_S4_MAX_LAUNCHES (default 100000) launches since the last set_iteration() (a training loop that stopped calling
# it); NUMBUG_S4_ALLOW_STALE_SEED=1 turns the second check into one warning. No device access.
# CUDA graphs: the host code runs once, at capture, so the capture is counted and replays are not; the graph reads
# the seed through nb_seed_ptr, so set_iteration() before each replay still renews the signs. A graph replayed for
# many steps without set_iteration() is not detected here.
_S4F = {"it": None, "n": 0, "max": int(os.environ.get("NUMBUG_S4_MAX_LAUNCHES", "100000")),
        "stale_ok": os.environ.get("NUMBUG_S4_ALLOW_STALE_SEED", "0") == "1", "warned": False}


def set_s4_max_launches(n: int):
    """Scheme 4 launches allowed between two set_iteration() calls before the stale-seed check fires."""
    _S4F["max"] = int(n)


def _s4_launch(what):
    if HASH:  # content-hash signs: no seed to keep fresh
        return
    f = _S4F
    if f["it"] is None:
        raise RuntimeError(f"numbug Scheme 4: {what} launched before scheme2.set_iteration(step) was called; call it "
                           "at the start of every training step (it renews the device seed of the tile signs)")
    f["n"] += 1
    if f["n"] > f["max"]:
        msg = (f"numbug Scheme 4: {f['n']} launches since set_iteration({f['it']}) (limit {f['max']}, "
               "NUMBUG_S4_MAX_LAUNCHES): the tile signs are not renewed; call set_iteration(step) every step")
        if not f["stale_ok"]:
            raise RuntimeError(msg + " (NUMBUG_S4_ALLOW_STALE_SEED=1 makes this a warning)")
        if not f["warned"]:
            import warnings

            f["warned"] = True
            warnings.warn(msg, stacklevel=3)


def last_iteration():
    """Step of the last set_iteration() call (None: never called in this process)."""
    return _state["it"] if _state.get("it_set") else None


def check_iteration(step):
    """Trainer-side check (call after set_iteration, e.g. before the first GEMM of a step): raise unless the last
    set_iteration() call was for `step`."""
    if last_iteration() != step:
        raise RuntimeError(f"numbug: scheme2.set_iteration({step}) was not called for this step (last: "
                           f"{last_iteration()})")


def _fmix_t(x):
    x = x & M32
    x = x ^ (x >> 16)
    x = (x * 0x85EBCA6B) & M32
    x = x ^ (x >> 13)
    x = (x * 0xC2B2AE35) & M32
    return x ^ (x >> 16)


def tile_bits(g, tm, tn, k):
    """Reference of the kernels' _nb_tile_bit: sigma bit (int64 0/1) of tiles (g, tm, tn) (broadcastable int64
    tensors / ints) under key k (int32 / uint32 bits: key(call, "A") ^ device seed). sigma = bit 0 of
    fmix32(k ^ h(g, tm, tn)), h = chained fmix32 of the coordinates: the key is mixed in by XOR after the coordinates
    (an additive key, fmix32(k + i * phi), would make every call a shifted window of one fixed sign sequence)."""
    h = _fmix_t(g ^ 0x9E3779B9)
    h = _fmix_t(h ^ tm)
    h = _fmix_t(h ^ tn)
    return _fmix_t((k & M32) ^ h) & 1


# ------------------------------------------------------------------ Scheme 4 content-hash signs (S4_SIGN=hash)
def sign_mode(sign=None) -> str:
    """"hash" or "seed": the given mode, default PRIMUS_TURBO_S4_SIGN."""
    m = S4_SIGN if sign is None else str(sign).lower()
    if m not in ("seed", "hash"):
        raise ValueError(f"numbug Scheme 4 sign mode {sign!r}: expected seed or hash")
    return m


def role_key(role: str) -> int:
    """Role key of the content-hash tile sign (int32 bits): NUMBUG_SEED and the GEMM role only (constant over a run)."""
    if role not in ROLES:
        raise RuntimeError(f"numbug Scheme 4 hash signs: GEMM role {role!r} is not one of {ROLES}")
    return i32(zlib.crc32(f"{SEED}/s4hash/{role}".encode()) * 0x9E3779B1)


def _fmix_i(x: int) -> int:
    x &= M32
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & M32
    x ^= x >> 13
    x = (x * 0xC2B2AE35) & M32
    return x ^ (x >> 16)


def content_key_ref(k: int, rows) -> int:
    """Reference of the kernels' _nb_content_key (int32 bits): key k (role_key) folded with 4 words of each row of
    rows = [A row, A scale row, B row, B scale row] (1-D uint8 tensors / bytes over the row's K range): h <-
    fmix32(h ^ w_i), w_i the little-endian int32 at byte 4 * ((i * L // 4) // 4), L = len(row), i = 0..3. An empty row
    (an empty variable-K group) folds four zero words."""
    h = k & M32
    for r in rows:
        b = bytes(r.contiguous().view(torch.uint8).cpu().numpy().tobytes()) if torch.is_tensor(r) else bytes(r)
        L = len(b)
        for i in range(4):
            o = 4 * ((i * L // 4) // 4)
            w = int.from_bytes(b[o:o + 4], "little") if L else 0
            h = _fmix_i(h ^ w)
    return i32(h)


def check_hash_operands(name, *ts):
    """Content-hash launches read 4-byte words of operand rows: every operand / scale tensor must be 1-byte, on the
    GPU, row-contiguous (last stride 1), 4-byte aligned, with every outer stride a multiple of 4 bytes."""
    for i, t in enumerate(ts):
        ok = (t.is_cuda and t.element_size() == 1 and t.stride(-1) == 1 and t.data_ptr() % 4 == 0
              and all(st % 4 == 0 for st in t.stride()[:-1]))
        if not ok:
            raise RuntimeError(f"numbug Scheme 4 hash signs: {name} operand {i} {tuple(t.shape)} stride {t.stride()} "
                               f"dtype {t.dtype} offset {t.data_ptr() % 16}: needs 1-byte, row-contiguous, 4-byte "
                               "aligned rows")


# ------------------------------------------------------------------ coverage guards
_inside = [0]


class raw:
    """Context for an instrumented FP8 GEMM kernel launch."""

    def __enter__(self):
        _inside[0] += 1

    def __exit__(self, *a):
        _inside[0] -= 1


_GUARD_HINT = {  # why an entry is not instrumented (error message only)
    "gemm_fp8_impl": "hipBLASLt / generic FP8 GEMM (dense E5M2 / HYBRID formats, shapes dsv4up does not take, "
                     "block-FP8 g90)",
    "gemm_fp8_accum_impl": "hipBLASLt / generic FP8 GEMM with accumulate (dense E5M2 / HYBRID formats, shapes "
                           "dsv4up does not take, block-FP8 g90)",
    "flydsl_gemm_nt": "FlyDSL dense FP8 GEMM",
    "gemm_fp8_block_concat_n": "block-FP8 (1x128 / 128x128) concat GEMM",
}


def guard(name, always=False):
    """always=True: this entry point is never part of an instrumented path (raise whenever COUNT)."""
    if COUNT and (always or _inside[0] == 0):
        why = _GUARD_HINT.get(name)
        raise RuntimeError(f"numbug: FP8 GEMM entry '{name}' reached outside the instrumented wrappers "
                           f"(scheme {SCHEME or 'plain'})"
                           + (f": {why} is not instrumented; under a sign scheme the dense FP8 GEMMs must run on "
                              "dsv4up / dsv4s (E4M3, MXFP8 or tensorwise) and the grouped ones on the Triton MXFP8 "
                              "kernels" if why else ""))


_ALLOW_UNINST = frozenset(s.strip() for s in os.environ.get("NUMBUG_ALLOW_UNINSTRUMENTED", "").split(",") if s.strip())
_ALLOW_LOGGED = set()


def refuse(entry):
    """Low-precision entry points that no sign scheme instruments (FP4 / FP6 GEMMs and MLPs, the fused-GLU grouped
    FP8 MLP, FP8 attention): raise when a scheme is active, so a run cannot silently mix signed and unsigned GEMMs.
    NUMBUG_ALLOW_UNINSTRUMENTED=entry[,entry...] lets the named entries run unsigned (logged once each). Plain runs:
    one global check."""
    if not ON:
        return
    if entry in _ALLOW_UNINST:
        if entry not in _ALLOW_LOGGED:
            _ALLOW_LOGGED.add(entry)
            print(f"[numbug] scheme {SCHEME}: '{entry}' runs without signs (NUMBUG_ALLOW_UNINSTRUMENTED)", flush=True)
        return
    raise RuntimeError(f"numbug sign scheme {SCHEME}: '{entry}' is not instrumented (the schemes cover the FP8 / MXFP8 "
                       "E4M3 GEMMs on dsv4up / dsv4s and the Triton grouped MXFP8 kernels only); use the FP8 GEMM "
                       f"path, or set NUMBUG_ALLOW_UNINSTRUMENTED={entry} to run it unsigned on purpose")


_type = {"t": None, "backend": None}


def set_type(t, backend):
    _type["t"], _type["backend"] = t, backend


def take_type():
    t, b = _type["t"], _type["backend"]
    if COUNT and t is None:
        raise RuntimeError("numbug: dense FP8 GEMM without a declared type (fwd/dgrad/wgrad)")
    _type["t"] = None
    return t, b


def _vec_info(n, k, dev):
    b = bits_k(n, k, dev)
    h = hashlib.blake2b(b.to(torch.uint8).cpu().numpy().tobytes(), digest_size=8).hexdigest()
    return dict(n=n, hash=h, frac_plus=float(1 - b.double().mean()))


NANCHK = os.environ.get("NUMBUG_NANCHK", "0") == "1"  # debug only: host-synced non-finite check per FP8 GEMM


def _bad8(x):
    """count of FP8 E4M3 NaN bytes (0x7F / 0xFF) per row of a 2D/3D uint8-viewable tensor -> (n_bad, first rows)"""
    u = x.view(torch.uint8)
    m = (u & 0x7F) == 0x7F
    r = m.reshape(-1, u.shape[-1]).any(1)
    return int(m.sum()), r.nonzero().flatten()[:8].tolist()


def nanchk(where, out, ops=(), scales=(), extra=""):
    """NUMBUG_NANCHK=1: raise with details if the GEMM output has non-finite entries (and report NaN bytes in the
    FP8 operands / 0xFF E8M0 scales, which may sit in padding rows)."""
    if not NANCHK:
        return
    nf = ~torch.isfinite(out)
    n = int(nf.sum())
    if n == 0:
        return
    rows = nf.reshape(-1, out.shape[-1]).any(1).nonzero().flatten()[:8].tolist()
    info = [f"{where}: out {tuple(out.shape)} {out.dtype} non-finite {n} (rows {rows}) {extra}"]
    for i, x in enumerate(ops):
        info.append(f"  op{i} {tuple(x.shape)} nan-bytes {_bad8(x)}")
    for i, x in enumerate(scales):
        u = x.view(torch.uint8)
        info.append(f"  scale{i} {tuple(x.shape)} 0xFF {int((u == 0xFF).sum())}")
    raise RuntimeError("numbug NANCHK\n" + "\n".join(info))


def nanchk_quant(where, x, x8, sc):
    """NUMBUG_NANCHK=1: bf16 input x of an MX quantization vs its FP8 output x8 (NaN bytes) and E8M0 scales sc."""
    if not NANCHK:
        return
    nx = int((~torch.isfinite(x)).sum())
    nb, rows = _bad8(x8)
    if nx == 0 and nb == 0:
        return
    info = [f"{where}: bf16 in {tuple(x.shape)} non-finite {nx}; fp8 out {tuple(x8.shape)} NaN bytes {nb} rows {rows}"]
    if nx == 0 and rows:
        r = rows[0]
        xr = x[r].float()
        u = x8.view(torch.uint8)[r]
        bad = ((u & 0x7F) == 0x7F).nonzero().flatten()[:8].tolist()
        info.append(f"  row {r}: amax {float(xr.abs().max()):.6g}; bad cols {bad}; x at bad {[float(xr[c]) for c in bad]}")
        su = sc.view(torch.uint8)
        info.append(f"  scales shape {tuple(sc.shape)} dtype {sc.dtype} 0xFF {int((su == 0xFF).sum())} min {int(su.min())} max {int(su.max())}")
    raise RuntimeError("numbug NANCHK quant\n" + "\n".join(info))


def record(kind, gtype, backend, M, N, K, rows, alt, call=None, nA=None, nB=None, dev=None, layer=None, gemm=None):
    """kind dense|grouped; rows / alt: scheme pieces applied; nA / nB: sign-vector lengths (must be M / N)."""
    if rows and not (nA == M and nB == N):
        raise RuntimeError(f"numbug record: {kind} {gtype} sign vector lengths {nA} / {nB} != M / N = {M} / {N}")
    want_rows = DENSE_ROWS if kind == "dense" else GROUPED_ROWS
    want_alt = DENSE_ALT if kind == "dense" else GROUPED_ALT
    if alt:
        need_k128(K, f"{kind} {gtype} GEMM")
    if COUNT and (bool(rows) != want_rows or bool(alt) != want_alt):
        raise RuntimeError(f"numbug: {kind} {gtype} GEMM ran with rows={rows} alt={alt}, scheme {SCHEME} wants "
                           f"rows={want_rows} alt={want_alt}")
    if LOG["on"]:
        r = dict(i=len(LOG["calls"]), kind=kind, type=gtype, backend=backend, M=int(M), N=int(N), K=int(K),
                 rows=bool(rows), alt=bool(alt), call=call, layer_pos=layer, gemm=gemm)
        if alt:
            r["kblocks"] = int(K) // P
        if TILE and alt:  # Scheme 4: the tile-sign key (sigma = tile_bits(.., key ^ device seed)) of this call
            r["tile"] = True
            r["s4_sign"] = S4_SIGN
            r["tile_key"] = role_key(gtype) if HASH and gtype in ROLES else ts_key(call)
            r["gran"] = GRAN
        if rows:
            r["A"] = _vec_info(nA, key(call, "A"), dev)
            r["B"] = _vec_info(nB, key(call, "B"), dev)
            r["A"]["key"] = key(call, "A")
        LOG["calls"].append(r)


EXPECTED = {  # per transformer layer and step (1 micro-batch): (kind, type) -> calls
    ("dense", "fwd"): 2, ("dense", "dgrad"): 2, ("dense", "wgrad"): 2,
    ("grouped", "fwd"): 2, ("grouped", "dgrad"): 2, ("grouped", "wgrad"): 2,
}


def check_step(calls, n_layers):
    """Validate one logged step: counts per (kind, type), scheme flags, sign-vector uniqueness; assign layers by the
    execution order (forward: layer 0..L-1, 4 calls each; backward: L-1..0, 8 calls each). Raises on failure."""
    errs = []
    cnt = {}
    for c in calls:
        cnt[(c["kind"], c["type"])] = cnt.get((c["kind"], c["type"]), 0) + 1
    for k, v in EXPECTED.items():
        if cnt.get(k, 0) != v * n_layers:
            errs.append(f"{k}: {cnt.get(k, 0)} calls, expected {v * n_layers}")
    if len(calls) != 12 * n_layers:
        errs.append(f"total {len(calls)} != {12 * n_layers}")
    fw = [c for c in calls if c["type"] == "fwd"]
    bw = [c for c in calls if c["type"] != "fwd"]
    pat_f = [("dense", "fwd"), ("dense", "fwd"), ("grouped", "fwd"), ("grouped", "fwd")]
    for li in range(n_layers):
        seg = fw[4 * li:4 * li + 4]
        if [(c["kind"], c["type"]) for c in seg] != pat_f:
            errs.append(f"forward pattern of layer {li}: {[(c['kind'], c['type']) for c in seg]}")
        for c in seg:
            c["layer"] = li
    for j, li in enumerate(range(n_layers - 1, -1, -1)):
        for c in bw[8 * j:8 * j + 8]:
            c["layer"] = li
    hs = [c[s]["hash"] for c in calls if c.get("rows") for s in ("A", "B")]
    wk = None
    if WKEY_STEP:  # weight-side vectors of fwd / dgrad repeat once per micro-batch, everything else unique
        wk = wkey_report(calls)
        hs = ([c["A"]["hash"] for c in calls if c.get("rows")]
              + [c["B"]["hash"] for c in calls if c.get("rows") and c["type"] == "wgrad"]
              + sorted({c["B"]["hash"] for c in calls if c.get("rows") and c["type"] != "wgrad"}))
        ga = int(os.environ.get("NUMBUG_GA", "1"))
        if wk["mult"] and wk["mult"] != [ga]:
            errs.append(f"weight sign vectors repeat {wk['mult']} times per step, expected {ga}")
        if wk["prod_diff_min"] is not None and not (0.45 <= wk["prod_diff_min"] <= wk["prod_diff_max"] <= 0.55):
            errs.append(f"sign products of micro-batches differ in {wk['prod_diff_min']:.3f}..{wk['prod_diff_max']:.3f}")
    dup = len(hs) - len(set(hs))
    fr = [c[s]["frac_plus"] for c in calls if c.get("rows") for s in ("A", "B")]
    sch = {}
    for c in calls:
        lab = {(False, False): "plain", (True, False): "s2", (False, True): "s1", (True, True): "s3"}[(c["rows"], c["alt"])]
        if c.get("tile"):
            lab = "s4"
        sch[lab] = sch.get(lab, 0) + 1
        c["scheme"] = lab
    want = SCHEME or "plain"
    if set(sch) != {want}:
        errs.append(f"per-call schemes {sch}, expected all {want}")
    if any(c["alt"] and c.get("kblocks") is None for c in calls):
        errs.append("alt call without kblocks")
    aerrs, asumm = check_attn(LOG["attn"])   # the FP8 attention calls of the same step (record_attn)
    errs += aerrs
    return errs, dict(counts={f"{k[0]}/{k[1]}": v for k, v in sorted(cnt.items())}, total=len(calls), per_call_scheme=sch,
                      backends=sorted({c["backend"] for c in calls}),
                      sign_vectors=len(hs), duplicate_hashes=dup, wkey=wk,
                      frac_plus_min=min(fr) if fr else None, frac_plus_max=max(fr) if fr else None, attn=asumm)


# ----------------------------------------------------------------------------------------------
# FP8 attention census: one record per forward / backward call of an FP8 attention kernel (gptoss_sink_attn_fp8),
# the attention twin of record() / check_step(). Per call, the scheme each product ran (the module's products():
# single-WMMA products QK* / dP* "sigma" or "plain", chained products "plain" / "s1" / "s4") and a call label:
#   plain: every product plain; s1: chained s1, single plain (Scheme 1 has no single-product treatment);
#   s4: chained s4 and every single product sigma; s4-partial: chained s4, a single product plain (A4_QK=0); mixed.
# The arm wants plain / s1 / s4 for NUMBUG_SCHEME unset / s1 / s4 (A4_SCHEME_MIXED=1: any one label).
# ----------------------------------------------------------------------------------------------
ATTN_EXPECT = {"layers": None}   # set by the trainer: {layer index: window (-1 = full)} of every layer whose core
                                 # attention must run the FP8 kernels this step ({}: none); None = not set
_ATTN_WANT = {"": "plain", "s1": "s1", "s4": "s4"}


def attn_label(products):
    single = {v for p, v in products.items() if p.startswith(("QK", "dP"))}
    chain = {v for p, v in products.items() if not p.startswith(("QK", "dP"))}
    if chain == {"plain"} and single <= {"plain"}:
        return "plain"
    if chain == {"s1"} and single <= {"plain"}:
        return "s1"
    if chain == {"s4"}:
        return "s4" if single <= {"sigma"} else "s4-partial"
    return "mixed"


def _attn_want():
    if os.environ.get("A4_SCHEME_MIXED", "0") == "1":
        return None
    return _ATTN_WANT.get(SCHEME)


def record_attn(model, pas, layer, sch, qk_sig, kernels, shape, window, products, word_t=None, key="call"):
    """one FP8 attention call (pas fwd / bwd). COUNT: raises at once unless the call's label is the arm's (a plain or
    partly signed attention call in a Scheme 1 / 4 arm stops the run); LOG on: the record for check_attn. word_t: the
    call's Scheme 4 seed word (int32 device scalar; read at check time, no sync here); key "tile": per-tile content
    words (PRIMUS_TURBO_S4_ATTN_KEY=tile), word_t is the run's base key."""
    lab = attn_label(products)
    want = _attn_want()
    if COUNT and want is not None and lab != want:
        raise RuntimeError(f"numbug: FP8 attention {pas} call of layer {layer} ran {lab} ({products}), scheme "
                           f"{SCHEME or 'plain'} wants {want} on every FP8 product")
    if LOG["on"]:
        LOG["attn"].append(dict(i=len(LOG["attn"]), model=model, pas=pas, layer=int(layer), label=lab, sch=int(sch),
                                qk_sig=bool(qk_sig), kernels=list(kernels), shape=[int(x) for x in shape],
                                window=int(window), products=dict(products), key=key,
                                word=word_t.detach().clone() if word_t is not None else None))


def check_attn(calls):
    """Validate one logged step's FP8 attention calls against ATTN_EXPECT: per pass one call per expected layer and
    micro-batch (totals as "attn/<pass>: N calls, expected L": a trainer with k micro-batches accepts k L), no call
    missing / extra, forward = backward per layer, the expected window, every label the arm's; Scheme 4: unique
    forward seed words, every backward word that of a forward call of its layer. Returns (errors, summary)."""
    errs = []
    idx = [i for i, c in enumerate(calls) if torch.is_tensor(c.get("word"))]
    if idx:
        for i, w in zip(idx, torch.stack([calls[i]["word"].reshape(()) for i in idx]).cpu().tolist()):
            calls[i]["word"] = int(w) & M32
    want = _attn_want()
    exp = ATTN_EXPECT.get("layers")
    cnt, labs = {}, {}
    for c in calls:
        cnt[(c["pas"], c["layer"])] = cnt.get((c["pas"], c["layer"]), 0) + 1
        labs[c["label"]] = labs.get(c["label"], 0) + 1
    per = {p: {l: n for (q, l), n in cnt.items() if q == p} for p in ("fwd", "bwd")}
    if exp is None:
        if calls:
            errs.append(f"attn: {len(calls)} FP8 attention calls but no expected layer set (scheme2.ATTN_EXPECT)")
    else:
        exp = {int(k): int(v) for k, v in exp.items()}
        for p in ("fwd", "bwd"):
            got = per[p]
            tot = sum(got.values())
            if tot != len(exp):
                errs.append(f"attn/{p}: {tot} calls, expected {len(exp)}")
            miss, extra = sorted(set(exp) - set(got)), sorted(set(got) - set(exp))
            if miss:
                errs.append(f"attn/{p}: no FP8 attention call in layers {miss}")
            if extra:
                errs.append(f"attn/{p}: FP8 attention calls in unexpected layers {extra}")
            if len(set(got.values())) > 1:
                errs.append(f"attn/{p}: per-layer call counts differ: {sorted(set(got.values()))}")
        badw = sorted({(c["layer"], c["window"]) for c in calls if c["layer"] in exp and c["window"] != exp[c["layer"]]})
        if badw:
            errs.append(f"attn: (layer, window) {badw[:8]} not the expected window")
    if per["fwd"] != per["bwd"]:
        errs.append(f"attn: forward / backward calls per layer differ: "
                    f"{sorted((l, per['fwd'].get(l, 0), per['bwd'].get(l, 0)) for l in set(per['fwd']) | set(per['bwd']) if per['fwd'].get(l, 0) != per['bwd'].get(l, 0))[:8]}")
    if calls and want is not None and set(labs) != {want}:
        errs.append(f"attn: per-call schemes {labs}, expected all {want}")
    if want is None and len(labs) > 1:
        errs.append(f"attn: per-call schemes {labs} (one scheme expected)")
    nw = None
    tkeys = {c.get("key", "call") for c in calls if c["sch"] == 4}
    if len(tkeys) > 1:
        errs.append(f"attn: Scheme 4 calls with both per-call and per-tile keys in one step ({sorted(tkeys)})")
    if tkeys == {"tile"}:  # per-tile content words: every call carries the base key, the words live in the kernels
        bk = {c["word"] for c in calls if c["sch"] == 4}
        from primus_turbo.triton.attention.fp8_attn_signs import attn_base_key

        if bk != {attn_base_key() & M32}:
            errs.append(f"attn: per-tile Scheme 4 calls whose base key is not the run's: {sorted(bk)[:4]}")
    elif "s4" in labs or "s4-partial" in labs:
        fw = [c["word"] for c in calls if c["pas"] == "fwd"]
        if any(w is None for w in fw):
            errs.append("attn: Scheme 4 forward call without a seed word")
        nw = len(set(fw))
        if HASH:  # content words: a recompute repeats its forward's word; distinct layers / inputs must not collide
            nl = len({(c["layer"], c["word"]) for c in calls if c["pas"] == "fwd"})
            if nl != nw:
                errs.append(f"attn: {nl - nw} Scheme 4 content words shared by forward calls of different layers")
        elif nw != len(fw):
            errs.append(f"attn: {len(fw) - nw} repeated Scheme 4 seed words among {len(fw)} forward calls")
        fwl = {}
        for c in calls:
            if c["pas"] == "fwd":
                fwl.setdefault(c["layer"], set()).add(c["word"])
        orphan = [c["i"] for c in calls if c["pas"] == "bwd" and c["word"] not in fwl.get(c["layer"], ())]
        if orphan:
            errs.append(f"attn: {len(orphan)} backward calls whose seed word is no forward word of their layer")
    return errs, dict(counts={p: sum(per[p].values()) for p in per}, layers=sorted(set(per["fwd"]) | set(per["bwd"])),
                      expected_layers=None if exp is None else len(exp), per_call_scheme=labs, want=want,
                      kernels=sorted({k for c in calls for k in c["kernels"]}),
                      products=sorted({f"{p}:{v}" for c in calls for p, v in c["products"].items()}),
                      unique_fwd_words=nw)


def wkey_report(calls):
    """WKEY_STEP: multiplicity of each fwd / dgrad weight sign vector in a step, and for consecutive micro-batches using
    the same weight vector the fraction of output elements whose sign product r_m s_n differs (= fraction of rows m
    whose activation / gradient sign differs; ~0.5 for independent keys)."""
    grp = {}
    for c in calls:
        if c.get("rows") and c["type"] != "wgrad":
            grp.setdefault(c["B"]["hash"], []).append(c)
    fr = []
    for cs in grp.values():
        for c1, c2 in zip(cs, cs[1:]):
            n = min(c1["A"]["n"], c2["A"]["n"])
            fr.append(float((bits_k(n, c1["A"]["key"], "cpu") != bits_k(n, c2["A"]["key"], "cpu")).double().mean()))
    return dict(mult=sorted({len(v) for v in grp.values()}), pairs=len(fr),
                prod_diff_min=min(fr) if fr else None, prod_diff_max=max(fr) if fr else None)


# ------------------------------------------------------------------ Triton sign-flip kernels
@triton.jit
def _hash_bit(idx, k):
    x = idx.to(tl.uint32) + k
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = ((x >> 16) ^ x) * 0x45D9F3B
    x = (x >> 16) ^ x
    return (x & 1).to(tl.int32)


@triton.jit
def _xor_kernel(x_ptr, y_ptr, R, C, stride_x, stride_y, nr, map_ptr, key_r, key_c, mask_val, alt_div, glob,
                gglob_ptr, HAS_GGLOB: tl.constexpr,
                HAS_ROW: tl.constexpr, HAS_COL: tl.constexpr, HAS_MAP: tl.constexpr, HAS_ALT: tl.constexpr,
                BR: tl.constexpr, BC: tl.constexpr, row0=0, col0=0):
    # row0 / col0: hash index of the first row / column (a block of a larger GEMM output, e.g. one split output)
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    rows = pr * BR + tl.arange(0, BR)
    cols = pc * BC + tl.arange(0, BC)
    rm = rows < R
    cm = cols < C
    kr = key_r.to(tl.uint32)
    kc = key_c.to(tl.uint32)
    flip = tl.zeros((BR, BC), dtype=tl.int32) + glob
    if HAS_GGLOB:  # per-group sign (3D [G, nr, C] output viewed as [G * nr, C])
        gg = tl.load(gglob_ptr + rows // nr, mask=rm, other=0)
        flip = flip ^ gg[:, None]
    if HAS_ALT:  # sigma(k // P): columns are in view units, alt_div = view columns per P-block
        flip = flip ^ ((cols // alt_div) & 1)[None, :]
    if HAS_ROW:
        if HAS_MAP:
            ri = tl.load(map_ptr + rows, mask=rm, other=-1)
            br = tl.where(ri >= 0, _hash_bit(tl.maximum(ri, 0), kr), 0)
        else:
            br = _hash_bit(rows % nr + row0, kr)
        flip = flip ^ br[:, None]
    if HAS_COL:
        bc = _hash_bit(cols + col0, kc)
        flip = flip ^ bc[None, :]
    m = rm[:, None] & cm[None, :]
    r64 = rows[:, None].to(tl.int64)
    v = tl.load(x_ptr + r64 * stride_x + cols[None, :], mask=m)
    v = v ^ tl.where(flip != 0, mask_val, 0).to(v.dtype)
    tl.store(y_ptr + r64 * stride_y + cols[None, :], v, mask=m)


def _launch(x2, y2, nr, kr, kc, mask_val, has_row, has_col, row_map=None, alt_div=0, glob=0, gglob=None, row0=0,
            col0=0):
    R, C = x2.shape
    BR, BC = 32, 256
    grid = (triton.cdiv(R, BR), triton.cdiv(C, BC))
    _xor_kernel[grid](x2, y2, R, C, x2.stride(0), y2.stride(0), nr, row_map if row_map is not None else x2,
                      kr, kc, mask_val, max(alt_div, 1), int(glob), gglob if gglob is not None else x2,
                      HAS_GGLOB=gglob is not None, HAS_ROW=has_row, HAS_COL=has_col,
                      HAS_MAP=row_map is not None, HAS_ALT=alt_div > 0, BR=BR, BC=BC, num_warps=4,
                      row0=int(row0), col0=int(col0))


def flip_rows(x8: torch.Tensor, k: int, row_dim: int, row_map=None, rows=True, alt=False) -> torch.Tensor:
    """New tensor: FP8 x8 ([R, C] with row_dim 0, or [G, N, C] with row_dim 1) with the sign bit flipped on every
    row whose hash bit is 1 (rows=True) XOR on every column in an odd 128-block (alt=True).
    row_map (int32 [R], optional, 2D only): hash index per row, -1 = no row flip."""
    if not (x8.element_size() == 1 and x8.is_contiguous()):
        raise RuntimeError(f"numbug flip_rows: needs a contiguous 1-byte tensor, got {x8.dtype} {tuple(x8.shape)} "
                           f"{tuple(x8.stride())}")
    C = x8.shape[-1]
    nr = x8.shape[row_dim]
    if not ((x8.dim() == 2 and row_dim == 0) or (x8.dim() == 3 and row_dim == 1)):
        raise RuntimeError(f"numbug flip_rows: unsupported shape {tuple(x8.shape)} / row_dim {row_dim}")
    y = torch.empty_like(x8)
    if C % 4 == 0:
        xv, yv, mv, w = x8.view(torch.int32).view(-1, C // 4), y.view(torch.int32).view(-1, C // 4), -0x7F7F7F80, 4
    else:
        xv, yv, mv, w = x8.view(torch.int8).view(-1, C), y.view(torch.int8).view(-1, C), -0x80, 1
    if xv.shape[0] and xv.shape[1]:
        _launch(xv, yv, nr, k, 0, mv, rows, False, row_map, alt_div=(P // w) if alt else 0)
    return y


def unsign_(out: torch.Tensor, k_rows: int, k_cols: int, rows=True, glob=0, gglob=None, row0=0,
            col0=0) -> torch.Tensor:
    """out[..., m, n] *= glob_sign * r_m r_n in place (sign-bit XOR, exact). out [M, N] (row stride arbitrary,
    unit column stride) or contiguous [G, M, N] (same r_m / r_n for every g). row0 / col0 (2D only): out is the
    block of a larger GEMM output starting at row row0, column col0 (hash indices m + row0, n + col0)."""
    if not ((row0 == 0 and col0 == 0) or out.dim() == 2):
        raise RuntimeError(f"numbug unsign_: row0 / col0 = {row0} / {col0} need a 2D output, got {tuple(out.shape)}")
    if NEG_NO_UNSIGN:
        return out
    if not (out.element_size() in (2, 4) and out.stride(-1) == 1):
        raise RuntimeError(f"numbug unsign_: needs a 16 / 32-bit output with unit column stride, got {out.dtype} "
                           f"{tuple(out.stride())}")
    it = torch.int16 if out.element_size() == 2 else torch.int32
    mv = -0x8000 if out.element_size() == 2 else -0x80000000
    if out.dim() == 3:
        if not out.is_contiguous():
            raise RuntimeError("numbug unsign_: a 3D output must be contiguous")
        o2 = out.view(it).view(-1, out.shape[-1])
        nr = out.shape[1]
    else:
        o2 = out.view(it)
        nr = out.shape[0]
    if gglob is not None and not (out.dim() == 3 and gglob.numel() == out.shape[0] and gglob.dtype == torch.int32):
        raise RuntimeError(f"numbug unsign_: per-group signs need a 3D output and int32 [G], got {tuple(out.shape)} / "
                           f"{gglob.dtype} {tuple(gglob.shape)}")
    if o2.numel() and (rows or glob or gglob is not None):
        _launch(o2, o2, nr, k_rows, k_cols, mv, rows, rows, glob=glob, gglob=gglob, row0=row0, col0=col0)
    return out


NEG_NO_UNSIGN = os.environ.get("NUMBUG_NEG_NO_UNSIGN", "0") == "1"       # negative control only
NEG_NO_EPI_SIGN = os.environ.get("NUMBUG_NEG_NO_EPI_SIGN", "0") == "1"   # negative control only


def pad_row_map(total_m: int, m_pad: int, offs_pad: torch.Tensor, offs: torch.Tensor, lens: torch.Tensor):
    """int32 [m_pad]: for each row of the rowwise-padded grouped layout (group g starts at offs_pad[g]) the tight
    token index (group g at offs[g]), -1 for padding rows. No host sync."""
    dev = offs_pad.device
    p = torch.arange(m_pad, device=dev, dtype=torch.int64)
    G = lens.numel()
    g = torch.searchsorted(offs_pad[1:G + 1].to(torch.int64).contiguous(), p, right=True).clamp_(max=G - 1)
    local = p - offs_pad.to(torch.int64)[g]
    valid = (local >= 0) & (local < lens.to(torch.int64)[g])
    return torch.where(valid, offs.to(torch.int64)[g] + local, torch.full_like(p, -1)).to(torch.int32)


# ------------------------------------------------------------------ dense dsv4up GEMM (C = A . B^T, A [M,K], B [N,K])
def dense_flip_a(a, c, rows=None, alt=None):
    rows = DENSE_ROWS if rows is None else rows
    alt = DENSE_ALT if alt is None else alt
    if not (rows or alt):
        return a
    return flip_rows(a, key(c, "A"), 0, rows=rows, alt=alt)


def dense_flip_b(b, c, rows=None):
    rows = DENSE_ROWS if rows is None else rows
    return flip_rows(b, key(c, "B"), 0) if rows else b


def dense_unsign_(res, c, K, rows=None, alt=None, row0=0, col0=0):
    rows = DENSE_ROWS if rows is None else rows
    alt = DENSE_ALT if alt is None else alt
    glob = 0
    if alt:
        need_k128(K, "dense output sign")
        glob = 0 if NEG_NO_EPI_SIGN else (K // P - 1) & 1
    return unsign_(res, key(c, "A"), key(c, "B"), rows=rows, glob=glob, row0=row0, col0=col0)


def i32(k: int) -> int:
    """uint32 key -> the int32 with the same bits (one kernel signature for every key)."""
    k &= M32
    return k - (1 << 32) if k >= (1 << 31) else k


def need_k128(K, what):
    """Scheme 1 alternation / Scheme 4 tile sign run over whole 128-K blocks: raise unless K % 128 == 0."""
    if int(K) % P:
        raise ValueError(f"numbug sign scheme {SCHEME or '(kernel test)'}: {what} needs K % {P} == 0, got K = {K}")


_FNUZ = tuple(d for d in (getattr(torch, "float8_e4m3fnuz", None), getattr(torch, "float8_e5m2fnuz", None)) if d)
_OCP8 = tuple(d for d in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None)) if d)


def need_ocp_fp8(what, *xs, e4m3=False):
    """Sign-scheme operands: the signs are XORs of the FP8 sign bit (0x80). That is exact on the OCP formats (0x80 is
    -0), but on the FNUZ formats 0x80 is NaN, so a signed zero would become NaN: raise unless every operand is OCP
    float8_e4m3fn / float8_e5m2. e4m3=True: the dense dsv4up / dsv4s kernels decode E4M3 only (dense E5M2 is not
    instrumented). Called on the sign-scheme branches only."""
    for x in xs:
        d = x.dtype
        if d not in _OCP8 or (e4m3 and d is not _OCP8[0]):
            why = ("FNUZ FP8 (0x80 is NaN there, so the sign XOR turns zeros into NaN)" if d in _FNUZ else
                   "E5M2 on the dense path (dsv4up / dsv4s take E4M3 only)" if d in _OCP8 else "not an OCP FP8 dtype")
            raise ValueError(f"numbug sign scheme {SCHEME or '(kernel test)'}: {what} operand dtype {d} is not "
                             f"supported: {why}")


def dense_nb(c, K, rows, alt, ts=False, dev=None, sign=None, role=None):
    """Kernel arguments of the fused dense signs for call c (same keys / bits as dense_flip_a / _b / dense_unsign_).
    ts: Scheme 4 tile sign (in-kernel alternation, NB_OPS=1; seed of device dev). sign: seed / hash (default
    PRIMUS_TURBO_S4_SIGN); hash: role (default: the type registered for call c) selects the role key."""
    glob = 0
    if alt:
        need_k128(K, "dense fused signs")
        glob = 0 if NEG_NO_EPI_SIGN else (K // P - 1) & 1
    out = (not NEG_NO_UNSIGN) and bool(rows or glob or ts)
    nb = dict(nb_key_a=i32(key(c, "A")), nb_key_b=i32(key(c, "B")), nb_glob=int(glob), NB_ROWS=int(bool(rows)),
              NB_ALT=int(bool(alt)), NB_OUT=int(out))
    if ts:
        if not alt or rows:
            raise RuntimeError(f"numbug Scheme 4 = Scheme 1 + tile sign: needs alt and no row signs (alt={alt}, "
                               f"rows={rows})")
        if sign_mode(sign) == "hash":
            if TS_MODE != 1:
                raise RuntimeError("numbug Scheme 4 hash signs: tile granularity only (NUMBUG_S4_GRAN=tile)")
            nb.update(NB_TS=1, NB_TSH=1, NB_OPS=1, nb_key_a=role_key(role or _CT.get(c)))
            return nb
        if TILE:
            _s4_launch("dense GEMM")
        nb.update(NB_TS=TS_MODE, NB_OPS=1, nb_seed_ptr=dseed(dev), nb_key_a=i32(ts_key(c)))
    return nb


def acc_mode(accumulate) -> int:
    """beta-1 epilogue mode of a dense GEMM call: 0 = none, 1 = fp32 add + one rounding, 2 = product rounded to C's
    dtype first (torch's add of two tensors of C's dtype)."""
    return 2 if (not isinstance(accumulate, bool) and accumulate == 2) else int(bool(accumulate))


def acc_add_(out, prod, mode):
    """out <- out + prod with the rounding of the kernel's beta-1 epilogue (reference of the fused epilogue): mode 1:
    prod fp32, out + prod in fp32, one rounding into out's dtype; mode 2: prod already rounded to out's dtype."""
    if mode == 2 or out.dtype == torch.float32:
        if prod.dtype != (out.dtype if mode == 2 else torch.float32):
            raise RuntimeError(f"numbug acc_add_: mode {mode}, out {out.dtype}: product dtype {prod.dtype}")
        out.add_(prod)
    else:
        if not (mode == 1 and prod.dtype == torch.float32):
            raise RuntimeError(f"numbug acc_add_: mode {mode}, out {out.dtype}: product dtype {prod.dtype}")
        out.copy_(out.float().add_(prod))
    return out


def _fused_operands(a, b, c, rows, alt):
    """Fused path: kernel arguments of call c and the operands carrying the producer signs (exact re-sign when the
    producer's tags do not match, counted in PRE_STATS)."""
    if TILE:  # Scheme 4: unsigned operands, every sign inside the kernel (no producer tags, no re-sign)
        PRESIGNED[0] = None
        return a, b, dense_nb(c, a.shape[1], rows, alt, ts=True, dev=a.device)
    nb = dense_nb(c, a.shape[1], rows, alt)
    pre = PRESIGNED[0]
    PRESIGNED[0] = None
    if pre is not None or not INKERNEL:  # operands signed by the producer (or re-signed here), output sign in the epilogue
        pa, pb = pre if pre is not None else (None, None)
        a = resign(a, pa, tag(key(c, "A"), rows, alt))
        b = resign(b, pb, tag(key(c, "B"), rows, False))
        nb["NB_OPS"] = 0
    return a, b, nb


def dense_gemm(raw_fn, a, b, ap, bp, out_dtype, c, rows=None, alt=None, out=None, fused=None, accumulate=False):
    """One dense dsv4up GEMM with the given scheme pieces (default: the active scheme). fused (default FUSED): signs
    inside the kernel (raw_fn must accept nb=). accumulate (1 / 2, see acc_mode): out += the unsigned product; fused:
    the kernel unsigns its fp32 accumulator before the old C is added; unfused (reference): the product goes to a
    fresh buffer (fp32 for mode 1), is unsigned and then added with acc_add_ (same bits)."""
    global CNEG_NOW
    alt = DENSE_ALT if alt is None else alt
    fused = FUSED if fused is None else fused
    mode = acc_mode(accumulate)
    if mode and out is None:
        raise ValueError("numbug dense_gemm: accumulate needs out")
    if fused:
        rows = DENSE_ROWS if rows is None else rows
        if not (rows or alt):
            with raw():
                return raw_fn(a, b, ap, bp, out_dtype, out=out, accumulate=accumulate)
        a, b, nb = _fused_operands(a, b, c, rows, alt)
        CNEG_NOW = bool(alt)
        try:
            with raw():
                res = raw_fn(a, b, ap, bp, out_dtype, out=out, nb=nb, accumulate=accumulate)
        finally:
            CNEG_NOW = False
        return res
    if TILE:
        raise RuntimeError("numbug: Scheme 4 has no unfused path (it runs in the GEMM main loop only); this call asked "
                           "for fused=False")
    CNEG_NOW = bool(alt)
    try:
        with raw():
            fa, fb = dense_flip_a(a, c, rows, alt), dense_flip_b(b, c, rows)
            if mode:
                prod = raw_fn(fa, fb, ap, bp, torch.float32 if mode == 1 else out.dtype)
            else:
                res = raw_fn(fa, fb, ap, bp, out_dtype, out=out)
    finally:
        CNEG_NOW = False
    if mode:
        return acc_add_(out, dense_unsign_(prod, c, a.shape[1], rows, alt), mode)
    return dense_unsign_(res, c, a.shape[1], rows, alt)


def dense_gemm_split(raw_fn, a, b, ap, bp, out0, out1, axis, c, rows=None, alt=None, fused=None, accumulate=False):
    """dense_gemm for the split-output GEMM (raw_fn = gemm_nt_split's raw launcher): C = A . B^T stored as out0 /
    out1 (axis "n": columns [0, s0) / [s0, N); "m": rows). The output sign is indexed by C's rows / columns, so the
    unfused reference unsigns out1 with the offset s0."""
    global CNEG_NOW
    alt = DENSE_ALT if alt is None else alt
    rows = DENSE_ROWS if rows is None else rows
    fused = FUSED if fused is None else fused
    mode = acc_mode(accumulate)
    if fused:
        if not (rows or alt):
            with raw():
                return raw_fn(a, b, ap, bp, out0, out1, axis, accumulate=accumulate)
        a, b, nb = _fused_operands(a, b, c, rows, alt)
        CNEG_NOW = bool(alt)
        try:
            with raw():
                return raw_fn(a, b, ap, bp, out0, out1, axis, accumulate=accumulate, nb=nb)
        finally:
            CNEG_NOW = False
    if TILE:
        raise RuntimeError("numbug: Scheme 4 has no unfused path (it runs in the GEMM main loop only); this call asked "
                           "for fused=False")
    s0 = out0.shape[1] if axis == "n" else out0.shape[0]
    CNEG_NOW = bool(alt)
    try:
        with raw():
            fa, fb = dense_flip_a(a, c, rows, alt), dense_flip_b(b, c, rows)
            if mode:
                tdt = torch.float32 if mode == 1 else out0.dtype
                t0 = torch.empty(out0.shape, dtype=tdt, device=out0.device)
                t1 = torch.empty(out1.shape, dtype=tdt, device=out1.device)
            else:
                t0, t1 = out0, out1
            raw_fn(fa, fb, ap, bp, t0, t1, axis)
    finally:
        CNEG_NOW = False
    K = a.shape[1]
    dense_unsign_(t0, c, K, rows, alt)
    dense_unsign_(t1, c, K, rows, alt, row0=s0 if axis == "m" else 0, col0=s0 if axis == "n" else 0)
    if mode:
        acc_add_(out0, t0, mode)
        acc_add_(out1, t1, mode)
    return out0, out1


# ------------------------------------------------------------------ grouped (Triton MX) launches
KERNEL_HIT = []  # names appended by the instrumented Triton grouped launchers


def epi_glob(K):
    """Output sign bit of Scheme 1 for a chain of K // 128 WMMAs: (-1)^(nb - 1)."""
    need_k128(K, "grouped output sign")
    return 0 if NEG_NO_EPI_SIGN else (K // P - 1) & 1


def wgrad_gglob(offs_pad, G):
    """Per-group output sign bit of Scheme 1 for the variable-K wgrad (sigma by global 128-block of the colwise-padded
    token axis; group g's chain covers blocks offs[g]/128 .. offs[g+1]/128 - 1): parity of its last block."""
    if NEG_NO_EPI_SIGN:
        return None
    o = offs_pad.to(torch.int64)
    return ((o[1:G + 1] // P - 1) & 1).to(torch.int32).contiguous()


FUSE_NOW = [None]  # fused-sign arguments for the next instrumented Triton grouped launch (set by grouped_launch)


def grouped_nb(kc_a, kc_b, rows, alt, glob=0, gglob=False, ops=1, ts=None, xb=None, role=None, sign=None):
    """Fused grouped-launch signs: keys of the call, scheme pieces, output global sign bit (fwd / dgrad: epi_glob) or
    per-group sign (wgrad: gglob=True -> parity of each group's last 128-block, computed in-kernel). ts (default:
    TILE): Scheme 4 tile sign, alternation in-kernel (ops forced to 1). xb (default: ts): variable-K wgrad applies the
    in-kernel K-block signs to its RHS tile instead of the LHS tile (bit-identical; the LHS placement spills). role
    (fwd / dgrad / wgrad) and sign (seed / hash, default PRIMUS_TURBO_S4_SIGN): the Scheme 4 sign source."""
    ts = TILE if ts is None else bool(ts)
    xb = ts if xb is None else bool(xb)
    if ts:
        if not alt or rows:
            raise RuntimeError(f"numbug Scheme 4 = Scheme 1 + tile sign: needs alt and no row signs (alt={alt}, "
                               f"rows={rows})")
        ops = 1
    gg = bool(gglob) and bool(alt) and not NEG_NO_EPI_SIGN
    out = (not NEG_NO_UNSIGN) and bool(rows or glob or gg or ts)
    return dict(ka=i32(kc_a), kb=i32(kc_b), rows=bool(rows), alt=bool(alt), glob=int(glob), gglob=gg, out=out,
                ops=int(ops), ts=ts, xb=bool(xb), role=role, sign=sign_mode(sign))


# ------------------------------------------------------------------ fused S3: producer-side operand signs
# The quantizers write the signed fp8 operands directly (same bits as flip_rows on their outputs): the dense Gluon
# mx_quant_dual (nb=) and the HIP MXFP8 dual quantizers (one-shot host parameters via primus_turbo_nb_set_sign).
# Copies consumed by a later backward GEMM are signed at forward time with the key of the predicted backward call
# (bwd_calls); the consumer checks the prediction and re-signs exactly (resign) when it is wrong or missing.
FWD_CALLS = [int(os.environ.get("NUMBUG_FWD_CALLS", "0")) or None]  # forward calls per micro-batch (learned)
_FWD_FIXED = FWD_CALLS[0] is not None
PRE_STATS = {"hit": 0, "miss": 0, "fallback": 0, "wstash": 0}
PRESIGNED = [None]  # (tag_a, tag_b) of the operands of the next dense gemm_nt (set by gemm_fp8_pad)


def note_backward():
    """Called at the start of every FP8 backward wrapper (before its call indices are taken): the first one of a step
    learns F = forward calls of a micro-batch (= calls made before the first backward). Micro-batch j then spans calls
    [3 F j, 3 F (j + 1)) (forward F, backward 2 F), so the prediction also holds with gradient accumulation."""
    if _state.get("phase") != "bwd":  # first backward wrapper of this micro-batch: F = its forward calls
        F = _state["call"] - _state.get("mb_start", 0)
        if FUSED and not _FWD_FIXED and F > 0:
            FWD_CALLS[0] = F
    _state["phase"] = "bwd"  # the next forward GEMM starts a new micro-batch (weight-key positions)


def bwd_calls(c):
    """Predicted (dgrad, wgrad) call indices of forward call c: the backward replays the forward GEMMs in reverse,
    two calls each, after all F forward calls of the micro-batch (3 F calls per micro-batch). None = unknown."""
    F = FWD_CALLS[0]
    if not F:
        return None
    s = peek_mb_start() if c == _state["call"] else _state.get("mb_start", 0)  # start call of c's micro-batch
    if not 0 <= c - s < F:
        return None
    cd = s + F + 2 * (F - 1 - (c - s))
    return cd, cd + 1


# Dense MX path (ops/gemm_mxfp8_gfx1250.py): micro-batch boundaries for the backward-call prediction, tracked here
# without touching the weight-key phase (_state["phase"] / fpos / mb_start), so the keys of every call stay the same.
_DMB = {"start": 0, "bwd": False}


def dense_mb_fwd():
    """Forward of the dense MX path: a forward after a backward starts a new micro-batch."""
    if _DMB["bwd"]:
        _DMB["start"], _DMB["bwd"] = _state["call"], False


def dense_mb_bwd():
    """Backward of the dense MX path: the first one of a micro-batch learns F (forward calls of the micro-batch)."""
    if not _DMB["bwd"]:
        F = _state["call"] - _DMB["start"]
        if FUSED and not _FWD_FIXED and F > 0:
            FWD_CALLS[0] = F
        _DMB["bwd"] = True


def dense_bwd_calls(c):
    """bwd_calls for the dense MX path (micro-batch start from dense_mb_fwd)."""
    F = FWD_CALLS[0]
    s = _DMB["start"]
    if not F or not 0 <= c - s < F:
        return None
    cd = s + F + 2 * (F - 1 - (c - s))
    return cd, cd + 1


def tag(k, rows, alt):
    """Sign content of a stored operand: (row-hash key or None, sigma applied). Scheme 4: operands never carry signs
    (the kernels apply them), so every wanted tag is the unsigned one and resign() is a no-op."""
    if TILE:
        return (None, False)
    return (k if rows else None, bool(alt))


def resign(x, have, want, row_dim=0, row_map=None, stat=None):
    """x (fp8) carries the signs `have` (tag, None = no signs); return a tensor carrying `want` (exact XOR).
    stat: counter for a needed re-sign (default miss / fallback)."""
    hk, ha = have if have is not None else (None, False)
    wk, wa = want
    if (hk, ha) == (wk, wa):
        PRE_STATS["hit"] += 1
        return x
    PRE_STATS[stat or ("miss" if have is not None else "fallback")] += 1
    if hk != wk:
        if hk is not None:
            x = flip_rows(x, hk, row_dim, row_map)
        if wk is not None:
            x = flip_rows(x, wk, row_dim, row_map)
    if ha != wa:
        x = flip_rows(x, 0, row_dim, rows=False, alt=True)
    return x


# Expert-weight stash (gradient accumulation): the grouped forward quantizes a bf16 expert weight Parameter with the
# producer signs of its call on the first micro-batch of a step and keeps both fp8 copies; later micro-batches of the
# same step (same iteration: weights only change in the optimizer step) re-sign that copy exactly to their own keys
# (one XOR pass per copy) instead of quantizing again. Primus then skips its own quantized-weight cache (WSTASH_ON).
WSTASH_ON = FUSED and not TILE and os.environ.get("NUMBUG_S3_WSTASH", "1") == "1"
WSTASH_GA = [os.environ.get("NUMBUG_S3_WSTASH_GA", "0") == "1"]  # set by Primus when a step has > 1 micro-batch
_WSTASH = {}


def _wkey(b):
    return (b.data_ptr(), tuple(b.shape), tuple(b.stride()), b.dtype, b.device)


def wstash_take(b, hs, row_dim=1):
    """Stashed (row, row_scale, col, col_scale) of weight b re-signed to the signs hs asks for (sets hs.row_tag /
    hs.col_tag), or None (not stashed in this iteration -> quantize and wstash_put)."""
    if not (WSTASH_ON and WSTASH_GA[0] and hs is not None and isinstance(b, torch.nn.Parameter)):
        return None
    it = _state["it"]
    for k_ in [k_ for k_, v_ in _WSTASH.items() if v_[0] != it]:
        del _WSTASH[k_]
    e = _WSTASH.get(_wkey(b))
    if e is None:
        return None
    _, (row, srow, col, scol), rt, ct = e
    (rk, rh, ra), (ck, ch, ca) = hs.row, hs.col
    wr, wc = tag(rk, rh, ra), tag(ck, ch, ca)
    row = resign(row, rt, wr, row_dim, stat="wstash")
    col = resign(col, ct, wc, row_dim, stat="wstash")
    hs.row_tag, hs.col_tag = wr, wc
    out = (row, srow, col, scol)
    _WSTASH[_wkey(b)] = (it, out, wr, wc)
    return out


def wstash_put(b, out, hs):
    """Stash the quantized copies of weight b (signs: hs.row_tag / hs.col_tag) for the rest of this iteration."""
    if WSTASH_ON and WSTASH_GA[0] and hs is not None and isinstance(b, torch.nn.Parameter):
        _WSTASH[_wkey(b)] = (_state["it"], tuple(out), tag_of(hs, "row"), tag_of(hs, "col"))


_HIPLIB = [None]


def _hiplib():
    if _HIPLIB[0] is None:
        import ctypes
        import primus_turbo

        p = os.path.join(os.path.dirname(primus_turbo.__file__), "lib", "libprimus_turbo_kernels.so")
        lib = ctypes.CDLL(p)
        lib.primus_turbo_nb_set_sign.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int]
        lib.primus_turbo_nb_pending.restype = ctypes.c_int
        _HIPLIB[0] = lib
    return _HIPLIB[0]


class hip_signs:
    """Signs for the next HIP MXFP8 dual quantization (rowwise / colwise output): row=(key, hash, alt),
    col=(key, hash, alt). .row_tag / .col_tag = what was applied (None = nothing, launch did not take them)."""

    def __init__(self, row, col):
        self.row, self.col = row, col

    def __enter__(self):
        (rk, rh, ra), (ck, ch, ca) = self.row, self.col
        self.rm = int(bool(rh)) | (int(bool(ra)) << 1)
        self.cm = int(bool(ch)) | (int(bool(ca)) << 1)
        _hiplib().primus_turbo_nb_set_sign((rk or 0) & M32, (ck or 0) & M32, self.rm, self.cm)
        return self

    def __exit__(self, et, *a):
        lib = _hiplib()
        taken = not lib.primus_turbo_nb_pending()
        if not taken:
            lib.primus_turbo_nb_set_sign(0, 0, 0, 0)
        (rk, rh, ra), (ck, ch, ca) = self.row, self.col
        ok = taken or (self.rm == 0 and self.cm == 0)
        self.row_tag = tag(rk, rh, ra) if ok else None
        self.col_tag = tag(ck, ch, ca) if ok else None


def signed_call(hs, fn, *a, **kw):
    """fn(*a, **kw) (one HIP MXFP8 dual quantization) under the hip_signs hs (None = unsigned)."""
    if hs is None:
        return fn(*a, **kw)
    with hs:
        return fn(*a, **kw)


def tag_of(hs, side):
    """Sign tag of the rowwise ("row") / colwise ("col") output of a hip_signs quantization (None = unsigned)."""
    return None if hs is None else getattr(hs, side + "_tag", None)


def mxq_nb(kr, rh, ra, kt, th, ta):
    """mx_quant_dual nb= argument (row copy: key kr, hash rh, sigma ra; transposed copy: kt, th, ta)."""
    return dict(kr=i32(kr or 0), kt=i32(kt or 0), rs=int(bool(rh)) | (int(bool(ra)) << 1),
                ts=int(bool(th)) | (int(bool(ta)) << 1))


def fused_kernel_args(name, K=None, beta_is_one=False):
    """Called by the instrumented Triton grouped launchers: extra kernel kwargs (empty = plain launch)."""
    f = FUSE_NOW[0]
    if f is None:
        return {}
    FUSE_NOW[0] = None  # exactly one launch per wrapped call
    if beta_is_one:  # the variable-K kernel would add the old C before the output sign: P + sign * C_old
        raise ValueError(f"numbug sign scheme {SCHEME or '(kernel test)'}: {name} with beta = 1 (accumulate into the "
                         "output, e.g. fused MoE wgrad accumulation into main_grad) is not supported; turn the "
                         "wgrad accumulation fusion off")
    if f["alt"] and K is not None:
        need_k128(K, name)
    kw = dict(nb_key_a=f["ka"], nb_key_b=f["kb"], NB_ROWS=int(f["rows"]), NB_ALT=int(f["alt"]), NB_OUT=int(f["out"]),
              NB_OPS=int(f.get("ops", 1)))
    if f.get("ts"):  # Scheme 4: tile sign under key ^ device seed (seed) / the tile's content key (hash)
        if GRAN != "tile":
            raise RuntimeError(f"numbug: NUMBUG_S4_GRAN={GRAN}: the grouped Scheme 4 kernels support tile mode only")
        if f.get("sign") == "hash":
            role = f.get("role") or ("wgrad" if name == "_grouped_mxfp8_variable_k_gemm_kernel" else None)
            if role is None:
                raise RuntimeError(f"numbug Scheme 4 hash signs: {name} launch without its GEMM role "
                                   "(grouped_nb role=)")
            kw.update(NB_TS=1, NB_TSH=1, nb_key_a=role_key(role))
        else:
            if TILE:
                _s4_launch(name)
            kw.update(NB_TS=1, nb_seed_ptr=dseed(torch.device("cuda", torch.cuda.current_device())))
        if XPOST:  # both grouped kernels: the sign XOR after the LDS read (nb_xpost.py)
            from primus_turbo import triton_stage_hooks

            if not any(k.startswith("nb_xpost_v") for k in getattr(triton_stage_hooks, "_TTGIR", {})):
                raise RuntimeError(f"numbug: {name} with NB_XPOST=1 needs the nb_xpost TTGIR hook (registered at "
                                   "import when NUMBUG_S4_XPOST is set); without it the operand stays unsigned")
            kw["NB_XPOST"] = 1
            XPOST_EXPECT[0] = name  # the hook must rewrite this compile (nb_xpost._hook raises otherwise)
    if name == "_grouped_mxfp8_persistent_gemm_kernel":
        kw["nb_glob"] = f["glob"]
    else:
        if name != "_grouped_mxfp8_variable_k_gemm_kernel":
            raise RuntimeError(f"numbug fused_kernel_args: unknown kernel {name!r}")
        if f["glob"] != 0:
            raise RuntimeError("numbug fused_kernel_args: the variable-K wgrad takes per-group signs, not glob")
        kw["NB_GGLOB"] = int(f["gglob"])
        if f.get("xb"):  # K-block signs on the RHS tile (bit-identical)
            kw["NB_XB"] = 1
    return kw


class grouped_launch:
    """raw() + C-neg compile selection + check that the expected Triton kernel ran (the C-neg hook only covers it).
    nb (grouped_nb): fused signs for this launch (NUMBUG_S3_FUSED)."""

    def __init__(self, alt, expect, nb=None):
        self.alt, self.expect, self.backend, self.nb = bool(alt), expect, None, nb

    def __enter__(self):
        global CNEG_NOW
        _inside[0] += 1
        CNEG_NOW = self.alt
        KERNEL_HIT.clear()
        FUSE_NOW[0] = self.nb
        return self

    def __exit__(self, et, *a):
        global CNEG_NOW
        _inside[0] -= 1
        CNEG_NOW = False
        if et is None and self.nb is not None and FUSE_NOW[0] is not None:
            FUSE_NOW[0] = None
            raise RuntimeError(f"numbug: fused signs for {self.expect} were not consumed by a kernel launch")
        FUSE_NOW[0] = None
        if et is None:
            hit = list(KERNEL_HIT)
            self.backend = "triton/" + ",".join(hit) if hit else "unknown"
            if (COUNT or self.alt) and hit != [self.expect]:
                raise RuntimeError(f"numbug: grouped FP8 GEMM ran {hit}, expected [{self.expect}]")


def launch_hit(name):
    """Called by the instrumented Triton launchers; returns the NUMBUG_CNEG constexpr for this launch."""
    global _CNEG_COMPILING
    KERNEL_HIT.append(name)
    XPOST_EXPECT[0] = None  # set again by fused_kernel_args for an NB_XPOST=1 launch
    _CNEG_COMPILING = int(CNEG_NOW)
    return int(CNEG_NOW)


# ------------------------------------------------------------------ C-neg on every dsv4up WMMA (Triton LLVM-IR hook)
# Sets the C-negate bit (modC bit 0 -> VOP3P neg_lo[2]) on every v_wmma(_scale)_f32_16x16x128 fp8 WMMA of the dsv4up
# compile with NUMBUG_CNEG=1. Each output chain runs its 128-K WMMAs in K order (BK 256 = two WMMAs per step, no
# split-K), so with sigma(b) = (-1)^b folded into A: stored acc_b = (-1)^b * sum_{j<=b} A_j.B_j, and the
# epilogue multiplies by (-1)^(nb-1).
_WMMA = _re.compile(r"(call <8 x float> @llvm\.amdgcn\.wmma\.(?:scale\.)?f32\.16x16x128\.(?:(?:fp8|bf8)\.(?:fp8|bf8)|f8f6f4)"
                    r"[^(]*\((?:i32 \d+, )?<16 x i32> [^,]+, (?:i32 \d+, )?<16 x i32> [^,]+, )i16 (\d+), ")
# Any WMMA intrinsic call in the IR (_WMMA must match every one of them in a sign-scheme compile: fail closed).
_WMMA_ANY = _re.compile(r"\bcall\b[^\n]*@llvm\.amdgcn\.wmma\.")
CNEG_STATS = {"kernels": 0, "wmma": 0, "already": 0, "plain_kernels": 0, "plain_wmma": 0, "isa_kernels": 0,
              "isa_wmma": 0}
ASM = {}  # variant (0 / 1) -> last amdgcn text of a dsv4up compile (for the ISA check)
CNEG_KERNELS = ("dsv4up_gemm_kernel", "dsv4up_split_kernel", "dsv4s_gemm_kernel", "_grouped_mxfp8_persistent_gemm_kernel",
                "_grouped_mxfp8_variable_k_gemm_kernel")


def _cneg(ll: str) -> str:
    names = [n for n in CNEG_KERNELS if f"@{n}" in ll]
    if not names:
        return ll
    n = len(_WMMA.findall(ll))
    if not _CNEG_COMPILING:
        CNEG_STATS["plain_kernels"] += 1
        CNEG_STATS["plain_wmma"] += n
        return ll
    n_any = len(_WMMA_ANY.findall(ll))
    if n == 0 or n_any != n:
        raise RuntimeError(
            f"numbug C-neg hook: sign-scheme compile of {names[0]}: {n} of {n_any} WMMA calls in the LLVM IR match "
            "the C-neg pattern. Every WMMA of a sign-scheme compile needs the C-negate bit (and there must be at "
            "least one); the Triton / LLVM IR text format probably changed. Refusing to compile.")
    CNEG_STATS["kernels"] += 1
    out = []
    for line in ll.split("\n"):
        m = _WMMA.search(line)
        if m:
            mod = int(m.group(2))
            if mod & 1:
                CNEG_STATS["already"] += 1
            CNEG_STATS["wmma"] += 1
            line = line[:m.start()] + m.group(1) + f"i16 {mod | 1}, " + line[m.end():]
        out.append(line)
    CNEG_STATS.setdefault("by_kernel", {}).setdefault(names[0], 0)
    CNEG_STATS["by_kernel"][names[0]] += n
    CNEG_STATS["last_ir"] = (names[0], n)  # cross-checked against the ISA by _asm_tap
    print(f"[numbug] C-neg hook: {names[0]} compile #{CNEG_STATS['kernels']}: {n} WMMA calls in LLVM IR negated "
          f"(already negated before: {CNEG_STATS['already']})", flush=True)
    return "\n".join(out)


def _asm_tap(src):
    for n in CNEG_KERNELS:
        if n in src:
            ASM[(n, _CNEG_COMPILING)] = src
            if n == "dsv4up_gemm_kernel":
                ASM[_CNEG_COMPILING] = src
            if _CNEG_COMPILING:
                _cneg_isa_check(n, src)
    return src


_CNEG_WARNED = set()


def _cneg_isa_check(name, src):
    """Sign-scheme compile of a CNEG kernel: every v_wmma of the ISA must carry the C-negate bit (neg_lo[2]) and
    there must be at least one; otherwise the compile fails (fail closed: a WMMA without C-neg breaks the Scheme 1
    chain and gives wrong values). An ISA count that differs from the IR count of the C-neg hook is logged once
    (codegen may legitimately duplicate a block; every copy still carries the bit)."""
    w, neg = isa_counts(src)
    CNEG_STATS["isa_kernels"] += 1
    CNEG_STATS["isa_wmma"] += w
    if w == 0 or neg != w:
        raise RuntimeError(
            f"numbug C-neg check: sign-scheme compile of {name}: {neg} of {w} v_wmma instructions in the ISA carry the "
            "C-negate bit (neg_lo[2]); a sign-scheme compile needs all of them, and at least one. Refusing to use it.")
    ir = CNEG_STATS.get("last_ir")
    if ir is not None and ir[0] == name and ir[1] != w and name not in _CNEG_WARNED:
        _CNEG_WARNED.add(name)
        import warnings

        warnings.warn(f"numbug C-neg check: {name}: {ir[1]} WMMA calls negated in the LLVM IR, {w} v_wmma in the ISA "
                      "(all negated)", RuntimeWarning)


def isa_counts(asm: str):
    """(WMMA instructions, those with C-neg) in a dsv4up amdgcn listing."""
    w = [l for l in asm.split("\n") if _re.search(r"\bv_wmma", l)]
    neg = [l for l in w if "neg_lo:[0,0,1]" in l or _re.search(r"neg_lo:\[\d,\d,1\]", l)]
    return len(w), len(neg)


def unpack_scales(packed, R, K):
    """dsv4up packed MX scales [R/128, K*4] uint8 -> E8M0 codes [R, K/32]
    (packed[c, kc*512 + j*16 + i*4 + s] = code[c*128 + i*32 + j, kc*4 + s])."""
    p = packed.view(torch.uint8).reshape(R // 128, K // 128, 32, 4, 4)  # c, kc, j, i, s
    return p.permute(0, 3, 2, 1, 4).reshape(R, K // 32)              # c, i, j | kc, s


# ------------------------------------------------------------------ in-kernel sign XOR on i32 (Triton LLVM-IR hook)
# The in-kernel sign flips of an FP8 operand fragment (Scheme 1 alternation, Scheme 4 tile sign: NB_OPS=1) reach the
# LLVM IR as `xor <N x i8> %v, splat (i8 -128)` (or an i8 vector mask), one per dword or wider of the loaded fragment.
# The AMDGPU backend turns `xor x, 0x80` into `add x, -128` and legalizes the illegal v4i8 add in 16-bit halves
# (v_add_nc_u16 / v_and_b16 / v_bitop3_b16 / v_xor_b16): 8-10 VALU per dword instead of one v_xor_b32, several x the
# main-loop code size, and enough extra live registers to spill in the 2 x 2 cluster dsv4up kernels. This rewrites each
# such XOR as bitcast -> `xor <N/4 x i32>` (mask splat(i8 m) -> splat(i32 m * 0x01010101)) -> bitcast back: plain LLVM
# xor, no inline asm, the same bits by construction. Only the sign-scheme compiles (NUMBUG_CNEG=1) of CNEG_KERNELS are
# rewritten; plain compiles pass through unchanged. NUMBUG_I8XOR_I32=0 turns it off.
# Runtime wave-uniform masks (one-copy Scheme 4 dsv4up: K-block mask = parity(k) ^ sigma) reach the IR as a splat
# `shufflevector (insertelement <N x i8> poison, i8 %s, 0), zeroinitializer`. A bitcast of that vector as the i32 mask
# lets the DAG combiner hoist the XOR back to v4i8 (both hands are bitcasts) and the 16-bit SWAR code returns, so for
# the dsv4up kernels the i32 mask is built from the scalar instead: zext(%s) * 0x01010101 (an SGPR; v_xor_b32 v, s, v).
I8XOR_STATS = {"kernels": 0, "xor": 0, "skipped": 0, "scalar_mask": 0, "by_kernel": {}}
_I8X = _re.compile(r"^(\s*)(%[\w.$-]+) = xor <(\d+) x i8> (%[\w.$-]+), (%[\w.$-]+|splat \(i8 (-?\d+)\))(.*)$")
_I8SPLAT = _re.compile(r"^\s*(%[\w.$-]+) = shufflevector <(\d+) x i8> (%[\w.$-]+), <\d+ x i8> (?:poison|undef), "
                       r"<\d+ x i32> zeroinitializer")
_I8INS0 = _re.compile(r"^\s*(%[\w.$-]+) = insertelement <\d+ x i8> (?:poison|undef), i8 (%[\w.$-]+), i(?:32|64) 0\b")
SCALAR_MASK_KERNELS = ("dsv4up_gemm_kernel", "dsv4up_split_kernel")


def _i8xor_i32(ll: str) -> str:
    names = [n for n in CNEG_KERNELS if f"@{n}" in ll]
    if not names or not _CNEG_COMPILING or " = xor <" not in ll:
        return ll
    lines = ll.split("\n")
    scalar_of = {}  # splat vector name -> its i8 scalar (dsv4up kernels only)
    if names[0] in SCALAR_MASK_KERNELS:
        ins0 = {}
        for line in lines:
            m = _I8INS0.match(line)
            if m:
                ins0[m.group(1)] = m.group(2)
        for line in lines:
            m = _I8SPLAT.match(line)
            if m and m.group(3) in ins0:
                scalar_of[m.group(1)] = ins0[m.group(3)]
    out, n, skip, nsc = [], 0, 0, 0
    for line in lines:
        m = _I8X.match(line)
        if not m or int(m.group(3)) % 4:
            skip += bool(m)
            out.append(line)
            continue
        ind, r, w, a, b, cb, tail = m.groups()
        w = int(w)
        t = "%nbx." + r[1:]
        vt = "i32" if w == 4 else f"<{w // 4} x i32>"
        out.append(f"{ind}{t}.a = bitcast <{w} x i8> {a} to {vt}{tail}")
        if cb is not None:
            k = (int(cb) & 0xFF) * 0x01010101
            k = k - (1 << 32) if k >= 1 << 31 else k
            kk = f"{k}" if w == 4 else f"splat (i32 {k})"
        elif b in scalar_of:  # runtime splat mask: i32 mask from the scalar (no vector bitcast)
            out.append(f"{ind}{t}.z = zext i8 {scalar_of[b]} to i32{tail}")
            out.append(f"{ind}{t}.k = mul i32 {t}.z, 16843009{tail}")
            if w == 4:
                kk = f"{t}.k"
            else:
                out.append(f"{ind}{t}.v = insertelement <{w // 4} x i32> poison, i32 {t}.k, i64 0{tail}")
                out.append(f"{ind}{t}.m = shufflevector <{w // 4} x i32> {t}.v, <{w // 4} x i32> poison, "
                           f"<{w // 4} x i32> zeroinitializer{tail}")
                kk = f"{t}.m"
            nsc += 1
        else:
            out.append(f"{ind}{t}.m = bitcast <{w} x i8> {b} to {vt}{tail}")
            kk = f"{t}.m"
        out.append(f"{ind}{t}.r = xor {vt} {t}.a, {kk}{tail}")
        out.append(f"{ind}{r} = bitcast {vt} {t}.r to <{w} x i8>{tail}")
        n += 1
    if n or skip:
        I8XOR_STATS["kernels"] += 1
        I8XOR_STATS["xor"] += n
        I8XOR_STATS["skipped"] += skip
        I8XOR_STATS["scalar_mask"] += nsc
        I8XOR_STATS["by_kernel"][names[0]] = I8XOR_STATS["by_kernel"].get(names[0], 0) + n
        print(f"[numbug] i8 XOR -> i32 hook: {names[0]}: {n} `xor <N x i8>` rewritten as i32 XOR"
              + (f" ({nsc} with a scalar runtime mask)" if nsc else "")
              + (f", {skip} left (width not a multiple of 4)" if skip else ""), flush=True)
    return "\n".join(out)


if DENSE_ALT or os.environ.get("NUMBUG_CNEG_HOOK", "0") == "1":
    # shared with the other Turbo IR transforms (dsv4up lockstep): one Triton stages hook applies all of them
    from primus_turbo import triton_stage_hooks as _tsh

    _tsh.register_llir("numbug_cneg_all_v4", _cneg)  # v4: + dsv4up_split_kernel, dsv4s_gemm_kernel
    _tsh.register_amdgcn("numbug_asm_tap", _asm_tap)
    if os.environ.get("NUMBUG_I8XOR_I32", "1") == "1":
        _tsh.register_llir("numbug_i8xor_i32_v2", _i8xor_i32)  # v2: scalar runtime masks (dsv4up)

if XPOST:  # independent of the C-neg hook: an NB_XPOST=1 compile without this hook would leave A unsigned
    from primus_turbo.triton.grouped_gemm import nb_xpost as _nb_xpost

    _nb_xpost.install()
    XPOST_EXPECT = _nb_xpost.EXPECT  # one list: fused_kernel_args sets it, the TTGIR hook checks it


# ------------------------------------------------------------------ in-situ accuracy probe (live training tensors)
# On probe iterations, for the FP8 GEMMs of layers PROBE["layers"] (default first / middle / last), the training
# kernel output (after the scheme's output sign) is compared with the FP64 product of the same quantized operands
# (sign flips undone, same scales; fused S3: the operands arrive producer-signed -> the probe undoes the `have` tags
# that training's resign() sees, see _probe_unsign) on a sub-block: rows [:R] x cols [:C] (dense / grouped fwd + dgrad: the largest
# group's first tokens; wgrad: [:256] x [:256] of every expert). "plain_rerun" re-runs the plain kernel on the same
# sub-block. Nothing here touches training state: no RNG, no call counter, outputs discarded.
_pos = {}


def gemm_id(kind, gtype):
    """(layer, gemm name) of the current call from its position in the step (forward: per layer qkv, proj, fc1, fc2;
    backward: layers in reverse, fc2 / fc1 / proj / qkv dgrad + wgrad)."""
    n = _pos.get((kind, gtype), 0)
    _pos[(kind, gtype)] = n + 1
    L = PROBE.get("L", 0)
    names = {("dense", True): ("qkv", "proj"), ("grouped", True): ("fc1", "fc2"),
             ("dense", False): ("proj", "qkv"), ("grouped", False): ("fc2", "fc1")}[(kind, gtype == "fwd")]
    layer = n // 2 if gtype == "fwd" else (L - 1 - n // 2 if L else -1 - n // 2)
    return layer, names[n % 2]


def peek_gemm_id(kind, gtype):
    """gemm_id of the next call of (kind, gtype) without advancing the position counter."""
    n = _pos.get((kind, gtype), 0)
    r = gemm_id(kind, gtype)
    _pos[(kind, gtype)] = n
    return r


def _want(layer):
    return PROBE["on"] and layer in PROBE.get("layers", ())


# Scheme 4 sigma tile of the probe's error clustering (z_rn_tile): the program tile of the FP8 GEMM kernels (dsv4up /
# grouped: one sigma per program tile, canonical 256 x 256); NUMBUG_PROBE_TILE="TM,TN".
PROBE_TILE = tuple(int(x) for x in os.environ.get("NUMBUG_PROBE_TILE", "256,256").split(","))


def _cl_var(e, key, m):
    """cluster-robust variance of mean(e) (clusters = values of key, factor G / (G - 1)) and the number of clusters."""
    es = torch.bincount(key, weights=e)
    ns = torch.bincount(key).to(e.dtype)
    keep = ns > 0
    es, ns = es[keep], ns[keep]
    g = int(keep.sum())
    return float((es - ns * m).pow(2).sum()) * g / max(g - 1, 1) / e.numel() ** 2, g


def _zr(m, v):
    return m / math.sqrt(v) if v > 0 else (0.0 if m == 0 else math.copysign(1e9, m))


def _rn_cast(r, dt):
    """correctly rounded (RNE) value of the fp64 tensor r in dtype dt, returned as fp64. A plain r.to(bfloat16 /
    float16) converts through fp32 and can round twice (e.g. 1 + 2^-8 + 2^-40 -> 1.0, RNE gives 1 + 2^-7). Here the
    fp32 step rounds to odd (truncate toward zero, set the last bit when inexact); fp32 keeps >= 2 more bits than
    bf16 / fp16 at every exponent, so the final RNE step is exact."""
    if dt == torch.float64:
        return r
    f = r.to(torch.float32)
    if dt == torch.float32:
        return f.to(torch.float64)
    over = f.to(torch.float64).abs() > r.abs()
    f = torch.where(over, torch.nextafter(f, torch.zeros_like(f)), f)
    inexact = (f.to(torch.float64) != r).to(torch.int32)
    return (f.view(torch.int32) | inexact).view(torch.float32).to(dt).to(torch.float64)


def _rn_stats(out_dt, o, r, rr, mask, shape):
    """error beyond correct rounding: value - RN_out_dtype(fp64 ref) (the output's own rounding is not the WMMA bias;
    on a sign-skewed product RN alone shows a mean). z_rn_tile: cluster-robust over the Scheme 4 sigma tiles
    (PROBE_TILE; the elements of one program tile share one sigma: anti-conservative if the tiles were smaller);
    z_rn_2way: two-way (output rows x columns: operand rows / columns are shared by every tile) for a product without
    a random sigma (plain, Scheme 1). n_tiles: with few tiles (dense / grouped sub-block 256 x 512: 2) the per-record
    z_rn_tile is not informative; pool bias_rn over the records of a GEMM class (one record = one independent sigma
    draw) instead."""
    dev = o.device
    idx = torch.arange(mask.numel(), device=dev).view(shape)
    cdim, rdim = shape[-1], shape[-2]
    col = idx % cdim
    row = (idx // cdim) % rdim
    grp = idx // (cdim * rdim)
    tm, tn = PROBE_TILE
    ntn = -(-cdim // tn)
    ntm = -(-rdim // tm)
    tile = ((grp * ntm + row // tm) * ntn + col // tn)[mask]
    rows = (grp * rdim + row)[mask]
    cols = (grp * cdim + col)[mask]
    rn = _rn_cast(r, out_dt)
    e = o - rn
    m = float(e.mean())
    vt, nt = _cl_var(e, tile, m)
    vr, _ = _cl_var(e, rows, m)
    vc, _ = _cl_var(e, cols, m)
    vi, _ = _cl_var(e, rows * (int(cols.max()) + 1) + cols, m)
    v2 = vr + vc - vi
    return dict(bias_rn=m / rr, z_rn_tile=_zr(m, vt), n_tiles=nt, z_rn_2way=_zr(m, v2 if v2 > 0 else max(vr, vc)),
                frac_rn_exact=float((e == 0).double().mean()), rn_bias=float((rn - r).mean()) / rr,
                out_dtype=str(out_dt).replace("torch.", ""))


def _stats(out, ref):
    dt = out.dtype
    out = out.to(torch.float64)
    m = ~((ref == 0) & (out == 0))  # drop exact-zero padding entries
    o, r = out[m], ref[m]
    e = o - r
    rr = r.pow(2).mean().sqrt()
    eb = o - _rn_cast(r, torch.bfloat16)
    nz = eb != 0
    st = dict(bias=float(e.mean() / rr), ci95=float(1.96 * e.std() / e.numel() ** 0.5 / rr),
              below=float((eb[nz] < 0).double().mean()) if nz.any() else float("nan"),
              rms=float(e.pow(2).mean().sqrt() / rr), snr_db=float(10 * torch.log10(r.pow(2).sum() / e.pow(2).sum())),
              n=int(e.numel()))
    st.update(_rn_stats(dt, o, r, float(rr), m, tuple(out.shape)))
    return st


def _hbits_t(idx, k):
    """torch twin of the Triton _hash_bit (same as bits_k) for arbitrary int64 hash indices."""
    x = (idx + (k & M32)) & M32
    for _ in range(2):
        x = (((x >> 16) ^ x) * 0x45D9F3B) & M32
    x = (x >> 16) ^ x
    return x & 1


def _probe_unsign(x8, have, rows_idx):
    """Probe only: copy of the fp8 sub-block x8 [r, K] (all K columns, global column 0 first) with the signs `have`
    removed (tag(): (row-hash key or None, sigma applied); None = unsigned). rows_idx: int64 [r] global hash index of
    each row (tight token index for the padded grouped layouts, -1 = no row sign). Exact sign-bit XOR, same bits as
    flip_rows; touches no training state (no PRE_STATS, no call / key counters)."""
    if have is None:
        return x8
    hk, ha = have
    if hk is None and not ha:
        return x8
    r, K = x8.shape
    flip = torch.zeros(r, K, dtype=torch.uint8, device=x8.device)
    if hk is not None:
        rb = torch.where(rows_idx >= 0, _hbits_t(rows_idx.clamp(min=0), hk), torch.zeros_like(rows_idx))
        flip ^= rb.to(torch.uint8)[:, None]
    if ha:
        flip ^= ((torch.arange(K, device=x8.device) // P) & 1).to(torch.uint8)[None, :]
    return (x8.contiguous().view(torch.uint8) ^ (flip << 7)).view(x8.dtype)


def _deq(x8, codes):
    return x8.to(torch.float64) * torch.exp2(codes.to(torch.float64) - 127.0).repeat_interleave(32, dim=1)


def _emit(kind, gtype, layer, name, K, kernel, plain, ref, absref=None, **kw):
    """absref: FP64 |A|.|B|^T on the sub-block -> abs_ratio = mean(|A||B|^T) / rms(exact) (perturbation calibration)."""
    if absref is not None:
        m = ~((ref == 0) & (absref == 0))
        kw["abs_ratio"] = float(absref[m].mean() / ref[m].pow(2).mean().sqrt())
        if INJ != 0.0:
            kw["inject"] = dict(k=INJ, gamma=GAMMA[name][gtype], expected_bias=-INJ * GAMMA[name][gtype] * kw["abs_ratio"])
    PROBE["out"].append(dict(kind=kind, type=gtype, layer=int(layer), gemm=name, K=int(K), scheme=SCHEME or "plain",
                             kernel=_stats(kernel, ref), plain_rerun=_stats(plain, ref), **kw))


def probe_dense(raw_fn, a, b, ap, bp, res, gtype, layer, name, R=256, C=512, have=None):
    """a [M, K], b [N, K] quantized operands as given to gemm_nt, ap / bp packed scales, res = training output [M, N].
    have: (tag_a, tag_b) signs a / b carry (fused S3 producer signs = PRESIGNED of the call; None = unsigned)."""
    if not _want(layer):
        return
    Kp = a.shape[1]
    R, C = min(R, a.shape[0]), min(C, b.shape[0])
    ha, hb = have if have is not None else (None, None)
    a1 = _probe_unsign(a[:R].contiguous(), ha, torch.arange(R, device=a.device))
    b1 = _probe_unsign(b[:C].contiguous(), hb, torch.arange(C, device=b.device))
    ap1, bp1 = ap[:R // 128].contiguous(), bp[:C // 128].contiguous()
    Ad, Bd = _deq(a1, unpack_scales(ap1, R, Kp)), _deq(b1, unpack_scales(bp1, C, Kp))
    ref = Ad @ Bd.T
    absref = Ad.abs() @ Bd.abs().T
    with raw():
        plain = raw_fn(a1, b1, ap1, bp1, res.dtype)
    kw = {"absref": absref}
    if gtype == "wgrad":  # K = tokens: where the large-magnitude tokens sit relative to the 128-blocks / sequences
        cm = Ad.abs().amax(0) * Bd.abs().amax(0)  # per-token max |a| * max |b| over the sub-block
        top = cm.topk(8).indices.tolist()
        e = (cm ** 2).view(-1, P).sum(1)
        kw.update(top_tokens=top, top_tokens_mod_8192=[k % 8192 for k in top],
                  top_tokens_block_parity=[(k // P) & 1 for k in top],
                  even_block_share_of_token_energy=float(e[0::2].sum() / e.sum()))
    _emit("dense", gtype, layer, name, Kp, res[:R, :C], plain, ref, M=int(a.shape[0]), N=int(b.shape[0]), **kw)


def probe_gnt(impl, a, a_s, b, b_s, out, group_lens, offs_pad, kw, gtype, layer, name, R=256, C=512, have=None):
    """grouped fwd / dgrad: a [M_pad, K] rowwise-padded, b [G, N, K] as quantized (have = (tag_a, tag_b): signs they
    carry, a's row hash indexed by tight token; None = unsigned); out = training output, tight rows.
    Sub-block: the largest group's first R tokens (padded row offs_pad[g], tight row sum(lens[:g])) x first C columns."""
    if not _want(layer):
        return
    gl = [int(x) for x in group_lens.tolist()]
    g = max(range(len(gl)), key=gl.__getitem__)  # largest group (group 0 is often empty in deep layers)
    n0 = min(R, gl[g])
    if n0 == 0:
        return
    p0, t0 = int(offs_pad[g]), sum(gl[:g])  # padded-layout row of the group start / tight token index
    C = min(C, b.shape[1])
    ha, hb = have if have is not None else (None, None)
    a1, as1 = a[p0:p0 + n0].contiguous(), a_s[p0:p0 + n0].contiguous()
    a1 = _probe_unsign(a1, ha, torch.arange(t0, t0 + n0, device=a.device))
    b1, bs1 = b[g:g + 1, :C].contiguous(), b_s[g:g + 1, :C].contiguous()
    b1 = _probe_unsign(b1[0], hb, torch.arange(C, device=b.device)).unsqueeze(0)
    Ad, Bd = _deq(a1, as1.view(torch.uint8)), _deq(b1[0], bs1[0].view(torch.uint8))
    ref = Ad @ Bd.T
    absref = Ad.abs() @ Bd.abs().T
    lens1 = torch.tensor([n0], device=a.device, dtype=group_lens.dtype)
    offs1 = torch.tensor([0, n0], device=a.device, dtype=torch.int64)
    with grouped_launch(False, "_grouped_mxfp8_persistent_gemm_kernel"):
        plain = impl(a1, b1, as1, bs1, lens1, offs1, group_offs_out=offs1, **kw)[:n0]
    _emit("grouped", gtype, layer, name, a.shape[1], out[t0:t0 + n0, :C], plain, ref, absref, M=int(out.shape[0]),
          N=int(b.shape[1]), group=g, rows=n0)


def probe_gwg(fn, got, ac, gs, as_, lens, offs, kw, grad_b, layer, name, R=256, C=256, have=None):
    """grouped wgrad: got [OUT_M, T_pad], ac [OUT_N, T_pad] as quantized (have = (tag_got, tag_ac), None = unsigned);
    grad_b = training output [G, OUT_M, OUT_N]."""
    if not _want(layer):
        return
    hg, ha = have if have is not None else (None, None)
    g1 = _probe_unsign(got[:R].contiguous(), hg, torch.arange(min(R, got.shape[0]), device=got.device))
    a1 = _probe_unsign(ac[:C].contiguous(), ha, torch.arange(min(C, ac.shape[0]), device=ac.device))
    gs1, as1 = gs[:R].contiguous(), as_[:C].contiguous()
    G1, A1 = _deq(g1, gs1.view(torch.uint8)), _deq(a1, as1.view(torch.uint8))
    op = offs.tolist()
    ref = torch.stack([G1[:, op[g]:op[g + 1]] @ A1[:, op[g]:op[g + 1]].T for g in range(len(op) - 1)])
    absref = torch.stack([G1[:, op[g]:op[g + 1]].abs() @ A1[:, op[g]:op[g + 1]].abs().T for g in range(len(op) - 1)])
    with grouped_launch(False, "_grouped_mxfp8_variable_k_gemm_kernel"):
        plain = fn(g1, a1, gs1, as1, lens, offs, **kw)
    _emit("grouped", "wgrad", layer, name, got.shape[1], grad_b[:, :R, :C], plain, ref, absref, M=int(got.shape[0]),
          N=int(ac.shape[0]), groups=len(op) - 1)


# ------------------------------------------------------------------ provenance (what a run's signs depend on)
# Bump KEY_VERSION whenever the sign bits of a given (SEED, step, call) change: key() / wkey() / dseed_value(), the
# hash (bits_k, the in-kernel row and tile hashes), the call order, or the Scheme 4 tile map. Code-generation hooks
# that leave the bits unchanged (NUMBUG_S4_XPOST nb_xpost, the i8 -> i32 XOR rewrite, the CWSR TDM v_nop / dup) do not
# bump it; provenance()["hooks"] records them.
KEY_VERSION = "nbkeys-1: crc32(SEED/it/call/side[/dpR]), crc32(SEED/it/wPOS/pass/B), crc32(SEED/it/dseed); fmix32 tiles"
KEY_VERSION_HASH = ("nbhash-1: Scheme 4 sigma = fmix32 tiles under fold16(crc32(SEED/s4hash/role), 4 words each of the "
                    "tile's first A row, A scale row, first B row, B scale row at 4*((i*L/4)/4))")


def provenance() -> dict:
    """Everything the sign bits of a run depend on besides the operands, as a JSON-serializable dict, for the run log or
    the checkpoint metadata. Under Scheme 4 a GEMM output is a function of (A, B, SEED, step, call index, DP rank on
    the activation side, tile configuration incl. the dsv4up cluster mode and the dsv4s tile); the same dict and the
    same call order reproduce it bit for bit. Fields:
      scheme       "plain" or s1 / s2 / s3 / s4 (NUMBUG_SCHEME)
      seed         NUMBUG_SEED
      key_version  KEY_VERSION (derivation of the keys and hashes)
      iteration    step of the last set_iteration() (None: never called)
      call         GEMM calls taken in the current step so far
      dseed        host copy of the Scheme 4 device seed (int32 bits; None before the first set_iteration)
      fused, wkey, dpkey, dp_rank   NUMBUG_S3_FUSED (implied by Scheme 4), NUMBUG_S3_WKEY, NUMBUG_S3_DPKEY, DP rank
      tile         dsv4up cluster setting, PRIMUS_TURBO_GEMM_EVICT_SAFE (forces cluster 1), the cluster minimum,
                   the dsv4s small-tile map and NUMBUG_S4_GRAN (tile / step / call)
      hooks        code-generation hooks (bit-identical by construction, recorded for audit): NUMBUG_S4_XPOST /
                   NUMBUG_S4_XPOST_VK, NUMBUG_I8XOR_I32, the CWSR TDM settings (PRIMUS_TURBO_GEMM_TDM_VNOP / _DUP /
                   _WAITCAP) and the registered Triton stage-hook names (versioned; they enter the compile cache keys)
      negative_controls   NUMBUG_NEG_* flags set (test mode only; must be empty in a real run)
    Wiring this into a trainer is up to the trainer (e.g. log it once and store it with every checkpoint)."""
    try:
        from primus_turbo.common import envs

        tile = dict(cluster=str(envs.PRIMUS_TURBO_DSV4UP_CLUSTER), evict_safe=bool(envs.PRIMUS_TURBO_GEMM_EVICT_SAFE),
                    cluster_min_ctas=int(envs.PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS),
                    smalltile=str(envs.PRIMUS_TURBO_DSV4UP_SMALLTILE))
    except Exception:  # informational only: fall back to the raw environment
        tile = dict(cluster=os.environ.get("PRIMUS_TURBO_DSV4UP_CLUSTER"),
                    evict_safe=os.environ.get("PRIMUS_TURBO_GEMM_EVICT_SAFE", "0") == "1",
                    cluster_min_ctas=os.environ.get("PRIMUS_TURBO_DSV4UP_CLUSTER_MIN_CTAS"),
                    smalltile=os.environ.get("PRIMUS_TURBO_DSV4UP_SMALLTILE"))
    tile["s4_gran"] = GRAN
    hooks = dict(s4_xpost=XPOST_MODE if XPOST else "0", s4_xpost_vk=XPOST_VK,
                 i8xor_i32=os.environ.get("NUMBUG_I8XOR_I32", "1") == "1",
                 tdm_vnop=os.environ.get("PRIMUS_TURBO_GEMM_TDM_VNOP", "1"),
                 tdm_dup=os.environ.get("PRIMUS_TURBO_GEMM_TDM_DUP", "0"),
                 tdm_waitcap=os.environ.get("PRIMUS_TURBO_GEMM_TDM_WAITCAP", "10"))
    try:
        from primus_turbo import triton_stage_hooks

        hooks["stage_hooks"] = triton_stage_hooks._key()[1]
    except Exception:  # informational only
        hooks["stage_hooks"] = None
    tile["s4_sign"] = S4_SIGN
    return dict(scheme=SCHEME or "plain", seed=SEED, key_version=KEY_VERSION_HASH if HASH else KEY_VERSION,
                iteration=last_iteration(),
                call=_state["call"], dseed=_state.get("dseed"), fused=bool(FUSED),
                wkey="step" if WKEY_STEP else "call", dpkey=bool(DPKEY), dp_rank=DP_RANK[0], tile=tile, hooks=hooks,
                negative_controls=list(_NEG_SET))
