"""Neural-arith v8 — two-pass clustered-CDF BWT + LZP prefilter +
cheaper BWT decode (v0.10.0 research round).

Stephen's directive: lzma-6 is a basement benchmark to soar past.
Superiority gate: ratio >= lzma6+3%, encode >= 1.5x, decode >=
1.25x, single-thread, docs + SciFact at 64KB/256KB/1MB.

What v8 changes vs v7 (measured ablations in
docs/NEURAL_CODEC_RESEARCH.md):

1. Two-pass clustered CDF tables replace the causal snapshot CDF.
   The encoder symbolizes the BWT+MTF stream, splits it into
   windows of 128 symbols, and clusters window distributions into
   K prototype tables (K=1/4/8 by segment symbol count, tuned) by integer cross-entropy-cost assignment
   (12 fixed iterations, deterministic). Tables are stored as
   6-bit code-length quanta (weight = 4096 * 2**(-q/4)); selectors
   are 3-bit packed. This is the frozen-snapshot idea made exact:
   the snapshot is stored once (K tables) instead of rebuilt
   causally, so the decoder does zero counting/rebuilding and the
   model sees the whole segment (local distribution drift is
   captured by selectors). Measured: -0.7% to -2.4% bytes vs v7
   snapshot across sizes/corpora; adaptive correction on top of
   the tables measured neutral and was dropped; prev-symbol-class
   contexts and segment splits measured worse and were dropped.

2. LZP prefilter path (bzip3 route): context-hash match prediction
   (4-byte context, 2**17 table, min match 32, 0xF2 escape/length
   stream) feeding the same clustered-CDF BWT path. Ablation
   verdict: ratio-neutral on docs/SciFact text at every min-match
   (12..64) and hash size (16..20 bits) — BWT already captures
   that redundancy; LZP pays only on strongly repetitive data.
   Unified mode therefore tries LZP only when the transformed
   stream is < 90% of input size, and keeps the smaller actual
   payload, so text ratio/encode never regress. Explicit
   ``lzp-bwt`` mode always uses it.

3. Cheaper BWT decode (profiled ns/symbol breakdown in research
   doc): symbol pass loses counts/rebuild entirely (stored
   tables + alias lookup + 8 interleaved rANS streams
   (16 measured slower), unrolled rounds, branchless renorm); inverse
   MTF uses a uint8 list with SIMD shuffle for front-16 moves
   (85-92% of literals) and fused occurrence counting; LF walk
   uses packed (lf,byte) entries, 8 checkpoint chains (16/32
   chains measured slower), prefetch-ahead.

Per-segment path choice by actual encoded size among
{ctx-bwt, lzp+ctx-bwt (screened), lz (screened by sampled mean
match > 24, as v7)}. Exact lossless, integer deterministic,
pure-Python reference bit-exact with native C, v1-v7 legacy
decode via registry, corruption refused, parallel == serial.
"""
from __future__ import annotations

import bisect
import ctypes
import hashlib
import struct
import time
from concurrent.futures import ThreadPoolExecutor

from ..util import ValidationError
from . import neural_arith2 as _v2
from . import neural_arith7 as _v7
from .neural_arith3 import BLOCK_BYTES, MAGIC, MAX_INPUT_BYTES

MODES = ("unified", "bwt", "lzp-bwt", "lz")
_MODE_NUM = {"unified": 0, "bwt": 1, "lzp-bwt": 2, "lz": 3}
PINNED = {
    "format_version": 8,
    "model": "unified-clustered-cdf-bwt-lzp-lz-v8",
    "paths": "per-segment screened actual-size choice: two-pass "
             "clustered-CDF BWT+MTF/RLE rANS vs LZP-prefilter+BWT "
             "(tried when transformed <90% of input) vs SA-candidate "
             "DP token-symbol rANS (sampled mean match > 24)",
    "suffix_array": "SA-IS native / prefix-doubling reference (identical SA)",
    "entropy": "8/16 interleaved rANS streams, integer-only, "
               "stored clustered CDF tables (6-bit quanta, 3-bit selectors)",
    "segment_bytes": BLOCK_BYTES,
    "block_bytes": BLOCK_BYTES,
}
CHAINS = 8
WINDOW = 128
CLUSTERS = 6
CLUSTER_ITERS = 12
RANS_L = 1 << 23
LZP_BITS = 17
LZP_MIN_MATCH = 32
LZP_MARK = 0xF2
# weight[q] = round(4096 * 2**(-q/4)), min 1. Identical constants
# in native C (mxna.c V8_QW6).
QW6 = (4096, 3444, 2896, 2435, 2048, 1722, 1448, 1218, 1024, 861,
       724, 609, 512, 430, 362, 304, 256, 215, 181, 152, 128, 108,
       91, 76, 64, 54, 45, 38, 32, 27, 23, 19, 16, 13, 11, 10, 8,
       7, 6, 5, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,
       1, 1, 1, 1, 1, 1, 1, 1)
_NEG_QW6 = [-w for w in QW6]


def _clusters_for(nsyms: int) -> int:
    # Tuned on docs+SciFact sweep (research doc): K=1 below 16K
    # symbols (table overhead dominates), K=4 at 64KB class,
    # K=8 at 256KB+ class.
    if nsyms >= 98304:
        return 8
    if nsyms >= 16384:
        return 4
    return 1


def _streams_for(nsyms: int) -> int:
    # 16 streams measured slower + 64B header vs 8 (sweep).
    return 8


def _quantize_q6(pf: int) -> int:
    """q minimizing |QW6[q]-pf|, ties to lowest q (mirrors C scan)."""
    # QW6 descending; find insertion point of pf.
    i = bisect.bisect_left(_NEG_QW6, -pf)
    best_q, best_d = 63, 1 << 30
    for q in range(max(0, i - 2), min(64, i + 3)):
        d = abs(QW6[q] - pf)
        if d < best_d:
            best_d, best_q = d, q
    # equal weights: lowest q with that weight wins on ties; the
    # scan above starts near pf, so walk down while weight equal
    # and distance equal.
    while best_q > 0 and abs(QW6[best_q - 1] - pf) == best_d:
        best_q -= 1
    return best_q


def _freq_from_q(qt, alpha):
    """Deterministic freq reconstruction from stored quanta.

    Identical in C and Python; depends only on qt/alpha so the
    decoder rebuilds the exact encoder tables.
    """
    wsum = sum(QW6[q] for q in qt)
    freq = [1 + (4096 - alpha) * QW6[q] // wsum for q in qt]
    total = sum(freq)
    if total > 4096:
        excess = total - 4096
        for s in range(alpha):
            if excess <= 0:
                break
            dec = excess * freq[s] // total
            if dec > freq[s] - 1:
                dec = freq[s] - 1
            freq[s] -= dec
            excess -= dec
        s = 0
        while excess > 0 and s < alpha:
            if freq[s] > 1:
                freq[s] -= 1
                excess -= 1
            s += 1
    elif total < 4096:
        bi = max(range(alpha), key=lambda s: (QW6[qt[s]], -s))
        freq[bi] += 4096 - total
    cum = [0] * (alpha + 1)
    run = 0
    for s in range(alpha):
        cum[s] = run
        run += freq[s]
    cum[alpha] = 4096
    return freq, cum


def _pack_bits(values, bits):
    out = bytearray()
    acc = 0
    accbits = 0
    mask = (1 << bits) - 1
    for v in values:
        acc |= (v & mask) << accbits
        accbits += bits
        while accbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            accbits -= 8
    if accbits:
        out.append(acc & 0xFF)
    return bytes(out)


def _unpack_bits(data, count, bits):
    need = (count * bits + 7) // 8
    if len(data) < need:
        raise ValidationError("truncated v8 packed field")
    out = []
    acc = 0
    accbits = 0
    ip = 0
    mask = (1 << bits) - 1
    for _ in range(count):
        while accbits < bits:
            acc |= data[ip] << accbits
            ip += 1
            accbits += 8
        out.append(acc & mask)
        acc >>= bits
        accbits -= bits
    return out, need


def _symbolize(data: bytes, sa):
    n = len(data)
    m = n + 1
    present = [0]
    seen = {0}
    L = [0] * m
    for i, p in enumerate(sa):
        pp = p - 1
        if pp < 0:
            pp = m - 1
        v = 0 if pp == n else data[pp] + 1
        L[i] = v
        if v not in seen:
            seen.add(v)
    present = sorted(seen)
    lst = list(present)
    posidx = {v: i for i, v in enumerate(lst)}
    symbols = []
    zero = 0
    for ch in L:
        p = posidx[ch]
        if p == 0:
            zero += 1
            continue
        if zero:
            z = zero
            while z > 0:
                symbols.append(0 if z & 1 else 1)
                z = (z - 1) >> 1
            zero = 0
        symbols.append(p + 1)
        del lst[p]
        lst.insert(0, ch)
        for q in range(p + 1):
            posidx[lst[q]] = q
    if zero:
        z = zero
        while z > 0:
            symbols.append(0 if z & 1 else 1)
            z = (z - 1) >> 1
    return symbols, present


def _cluster_tables(symbols, alpha):
    """Integer deterministic clustering; returns (qt_tables, assign)."""
    nsyms = len(symbols)
    k_clusters = _clusters_for(nsyms)
    nwin = (nsyms + WINDOW - 1) // WINDOW
    # sparse window counts: list of (sym, count)
    win_sparse = []
    for w in range(nwin):
        counts = {}
        for sym in symbols[w * WINDOW:(w + 1) * WINDOW]:
            counts[sym] = counts.get(sym, 0) + 1
        win_sparse.append(sorted(counts.items()))
    proto = []
    for k in range(k_clusters):
        w = k * nwin // k_clusters
        tot = sum(c for _, c in win_sparse[w])
        pf = [0] * alpha
        for sym, c in win_sparse[w]:
            pf[sym] = c * 4096 // tot if tot else 0
        proto.append(pf)
    assign = [0] * nwin
    qt = [[63] * alpha for _ in range(k_clusters)]
    for _ in range(CLUSTER_ITERS):
        for k in range(k_clusters):
            qt[k] = [_quantize_q6(pf) for pf in proto[k]]
        for w in range(nwin):
            best, bk = None, 0
            for k in range(k_clusters):
                qtk = qt[k]
                cost = 0
                for sym, c in win_sparse[w]:
                    cost += c * qtk[sym]
                if best is None or cost < best:
                    best, bk = cost, k
            assign[w] = bk
        sums = [[0] * alpha for _ in range(k_clusters)]
        for w in range(nwin):
            row = sums[assign[w]]
            for sym, c in win_sparse[w]:
                row[sym] += c
        for k in range(k_clusters):
            tot = sum(sums[k])
            if tot:
                proto[k] = [v * 4096 // tot for v in sums[k]]
            else:
                proto[k] = [0] * alpha
    for k in range(k_clusters):
        qt[k] = [_quantize_q6(pf) for pf in proto[k]]
    return qt, assign


def _ctx_bwt_encode_py(data: bytes, sa, rank) -> bytes:
    n = len(data)
    symbols, present = _symbolize(data, sa)
    alpha = len(present) + 1
    nsyms = len(symbols)
    qt, assign = _cluster_tables(symbols, alpha)
    tables = [_freq_from_q(qt[k], alpha) for k in range(len(qt))]
    out = bytearray()
    chunk = max(1, (n + CHAINS - 1) // CHAINS)
    for c in range(CHAINS):
        end = min((c + 1) * chunk, n)
        out += struct.pack("<I", rank[end])
    bitmap = bytearray(33)
    for v in present:
        bitmap[v >> 3] |= 1 << (v & 7)
    out += bitmap
    out += struct.pack("<I", nsyms)
    flat_q = [q for row in qt for q in row]
    out += _pack_bits(flat_q, 6)
    out += _pack_bits(assign, 3)
    streams = _streams_for(nsyms)
    bufs = [bytearray() for _ in range(streams)]
    states = [0] * streams
    for s in range(streams):
        x = RANS_L
        i = nsyms - 1 - ((nsyms - 1 - s) & (streams - 1)) if nsyms else -1
        while i >= 0:
            k = assign[i // WINDOW]
            freq, cum = tables[k]
            sym = symbols[i]
            f = freq[sym]
            xmax = ((RANS_L >> 12) << 8) * f
            while x >= xmax:
                bufs[s].append(x & 0xFF)
                x >>= 8
            x = ((x // f) << 12) + (x % f) + cum[sym]
            i -= streams
        states[s] = x
    for s in range(streams):
        out += struct.pack("<I", len(bufs[s]))
    for s in range(streams):
        out += struct.pack("<I", states[s])
    for s in range(streams):
        out += bufs[s][::-1]
    return bytes(out)


def _ctx_bwt_decode_py(payload: bytes, out_len: int) -> bytes:
    n = out_len
    m = n + 1
    if len(payload) < CHAINS * 4 + 33 + 4:
        raise ValidationError("truncated v8 bwt payload")
    checkpoints = [struct.unpack_from("<I", payload, c * 4)[0]
                   for c in range(CHAINS)]
    bitmap = payload[CHAINS * 4:CHAINS * 4 + 33]
    present = [v for v in range(257) if bitmap[v >> 3] & (1 << (v & 7))]
    if not present or present[0] != 0:
        raise ValidationError("v8 bwt bitmap missing sentinel")
    alpha = len(present) + 1
    p = CHAINS * 4 + 33
    nsyms = struct.unpack_from("<I", payload, p)[0]
    p += 4
    if nsyms > 2 * m + 16:
        raise ValidationError("v8 bwt symbol count out of range")
    k_clusters = _clusters_for(nsyms)
    nwin = (nsyms + WINDOW - 1) // WINDOW
    flat_q, used = _unpack_bits(payload[p:], k_clusters * alpha, 6)
    p += used
    assign, used = _unpack_bits(payload[p:], nwin, 3)
    p += used
    if any(a >= k_clusters for a in assign):
        raise ValidationError("v8 selector out of range")
    tables = [_freq_from_q(flat_q[k * alpha:(k + 1) * alpha], alpha)
              for k in range(k_clusters)]
    streams = _streams_for(nsyms)
    if len(payload) - p < streams * 8:
        raise ValidationError("truncated v8 rANS streams")
    lens = [struct.unpack_from("<I", payload, p + 4 * s)[0]
            for s in range(streams)]
    p += 4 * streams
    state = [struct.unpack_from("<I", payload, p + 4 * s)[0]
             for s in range(streams)]
    p += 4 * streams
    strm = []
    for s in range(streams):
        if p + lens[s] > len(payload):
            raise ValidationError("truncated v8 rANS stream data")
        strm.append(payload[p:p + lens[s]])
        p += lens[s]
    if p != len(payload):
        raise ValidationError("v8 bwt payload length mismatch")
    spos = [0] * streams
    symbols = [0] * nsyms
    for i in range(nsyms):
        k = assign[i // WINDOW]
        freq, cum = tables[k]
        s = i & (streams - 1)
        x = state[s]
        slot = x & 4095
        sym = bisect.bisect_right(cum, slot) - 1
        if sym >= alpha:
            raise ValidationError("v8 symbol out of range")
        x = freq[sym] * (x >> 12) + ((x & 4095) - cum[sym])
        while x < RANS_L:
            byte = strm[s][spos[s]] if spos[s] < lens[s] else 0
            spos[s] += 1
            x = (x << 8) | byte
        state[s] = x
        symbols[i] = sym
    # inverse MTF
    lst = list(range(len(present)))
    lidx = []
    i = 0
    while i < nsyms:
        sym = symbols[i]
        i += 1
        if sym < 2:
            run = 1 if sym == 0 else 2
            mult = 2
            while i < nsyms and symbols[i] < 2:
                run += (1 if symbols[i] == 0 else 2) * mult
                mult <<= 1
                i += 1
                if run > m:
                    raise ValidationError("v8 zero run overflow")
            if len(lidx) + run > m:
                raise ValidationError("v8 L column overflow")
            lidx.extend([lst[0]] * run)
        else:
            pp = sym - 1
            if pp >= len(present) or len(lidx) >= m:
                raise ValidationError("v8 MTF index out of range")
            ch = lst[pp]
            lidx.append(ch)
            del lst[pp]
            lst.insert(0, ch)
    if len(lidx) != m:
        raise ValidationError("v8 L column length mismatch")
    counts = [0] * len(present)
    for v in lidx:
        counts[v] += 1
    if counts[0] != 1:
        raise ValidationError("v8 sentinel count invalid")
    starts = []
    run = 0
    for v in range(len(present)):
        starts.append(run)
        run += counts[v]
    occ = [0] * len(present)
    lf = [0] * m
    for i, v in enumerate(lidx):
        lf[i] = starts[v] + occ[v]
        occ[v] += 1
    out = bytearray(n)
    chunk = max(1, (n + CHAINS - 1) // CHAINS)
    for c in range(CHAINS):
        start = min(c * chunk, n)
        end = min((c + 1) * chunk, n)
        idx = checkpoints[c]
        if idx >= m:
            raise ValidationError("v8 checkpoint out of range")
        pos = end - 1
        while pos >= start:
            v = present[lidx[idx]]
            if v < 1:
                raise ValidationError("v8 sentinel in output walk")
            out[pos] = v - 1
            idx = lf[idx]
            pos -= 1
    return bytes(out)


def _lzp_hash(ctx: int) -> int:
    return ((ctx >> 15) ^ ctx ^ (ctx >> 3)) & ((1 << LZP_BITS) - 1)


def _lzp_ctx(data, i: int) -> int:
    return (data[i - 4] | (data[i - 3] << 8) | (data[i - 2] << 16)
            | (data[i - 1] << 24))


def lzp_encode(data: bytes) -> bytes:
    n = len(data)
    table = [-1] * (1 << LZP_BITS)
    out = bytearray()
    i = 0
    while i < n:
        cand = -1
        if i >= 4:
            cand = table[_lzp_hash(_lzp_ctx(data, i))]
        length = 0
        if cand >= 0:
            maxlen = n - i
            while length < maxlen and data[cand + length] == data[i + length]:
                length += 1
        if length >= LZP_MIN_MATCH:
            out.append(LZP_MARK)
            v = length - LZP_MIN_MATCH
            while v >= 254:
                out.append(254)
                v -= 254
            out.append(v)
            consumed = length
        else:
            b = data[i]
            out.append(b)
            if b == LZP_MARK:
                out.append(255)
            consumed = 1
        for j in range(i, i + consumed):
            if j >= 4:
                table[_lzp_hash(_lzp_ctx(data, j))] = j
        i += consumed
    return bytes(out)


def lzp_decode(data: bytes, out_len: int) -> bytes:
    table = [-1] * (1 << LZP_BITS)
    out = bytearray()
    i = 0
    while len(out) < out_len:
        if i >= len(data):
            raise ValidationError("truncated LZP stream")
        b = data[i]
        i += 1
        start = len(out)
        if b != LZP_MARK:
            out.append(b)
            consumed = 1
        else:
            if i >= len(data):
                raise ValidationError("truncated LZP escape")
            c = data[i]
            i += 1
            if c == 255:
                out.append(LZP_MARK)
                consumed = 1
            else:
                length = LZP_MIN_MATCH
                while c == 254:
                    length += 254
                    if i >= len(data):
                        raise ValidationError("truncated LZP length")
                    c = data[i]
                    i += 1
                    if c == 255:
                        raise ValidationError("invalid LZP length")
                length += c
                if start < 4:
                    raise ValidationError("LZP match before context")
                cand = table[_lzp_hash(_lzp_ctx(out, start))]
                if cand < 0 or cand >= start:
                    raise ValidationError("LZP match candidate invalid")
                if start + length > out_len:
                    raise ValidationError("LZP match overflow")
                for t in range(length):
                    out.append(out[cand + t])
                consumed = length
        for j in range(start, start + consumed):
            if j >= 4:
                table[_lzp_hash(_lzp_ctx(out, j))] = j
    if i != len(data):
        raise ValidationError("LZP stream length mismatch")
    return bytes(out)


def _sa_rank_lcp(data):
    t = [b + 1 for b in data] + [0]
    sa = _v7._build_sa(t)
    rank, lcp = _v7._rank_lcp(t, sa)
    return sa, rank, lcp


def _lzp_payload_py(data):
    transformed = lzp_encode(data)
    tsa, trank, _ = _sa_rank_lcp(transformed)
    return (bytes([2]) + struct.pack("<I", len(transformed))
            + _ctx_bwt_encode_py(transformed, tsa, trank))


def _encode_block_py(data, mode):
    if not data:
        return b"\x00"
    sa, rank, lcp = _sa_rank_lcp(data)
    if mode == "bwt":
        return bytes([0]) + _ctx_bwt_encode_py(data, sa, rank)
    if mode == "lz":
        return bytes([1]) + _v7._lz_encode_py(data, sa, rank, lcp)
    if mode == "lzp-bwt":
        return _lzp_payload_py(data)
    # unified: screened actual-size choice
    ctx = bytes([0]) + _ctx_bwt_encode_py(data, sa, rank)
    candidates = [(len(ctx), 0, ctx)]
    if len(data) >= 32768:
        transformed = lzp_encode(data)
        if len(transformed) < 0.80 * len(data):
            tsa, trank, _ = _sa_rank_lcp(transformed)
            payload = (bytes([2]) + struct.pack("<I", len(transformed))
                       + _ctx_bwt_encode_py(transformed, tsa, trank))
            candidates.append((len(payload), 1, payload))
    # Cost-bounded LZ trial (v0.12.0 defect fix, mirrors native)
    mean_match = _v7._sample_mean_match(data, sa, rank, lcp)
    if 24 < mean_match <= 256 and min(c[0] for c in candidates) * 4 >= len(data):
        payload = bytes([1]) + _v7._lz_encode_py(data, sa, rank, lcp)
        candidates.append((len(payload), 2, payload))
    candidates.sort(key=lambda c: (c[0], c[1]))
    return candidates[0][2]


def _decode_block_py(payload, out_len):
    if out_len == 0:
        return b""
    if not payload:
        raise ValidationError("neural-arith v8: empty segment")
    path = payload[0]
    if path == 0:
        return _ctx_bwt_decode_py(payload[1:], out_len)
    if path == 1:
        return _v7._lz_decode_py(payload[1:], out_len)
    if path == 2:
        if len(payload) < 5:
            raise ValidationError("neural-arith v8: truncated lzp segment")
        tlen = struct.unpack_from("<I", payload, 1)[0]
        if tlen > 2 * out_len + 64:
            raise ValidationError(
                "neural-arith v8: lzp transformed length out of range")
        transformed = _ctx_bwt_decode_py(payload[5:], tlen)
        return lzp_decode(transformed, out_len)
    raise ValidationError("neural-arith v8: bad segment path")


# ---------------- native accelerator ----------------
def _native_v8():
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v8"):
        return None
    lib.mxna_encode_block_v8.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_int]
    lib.mxna_encode_block_v8.restype = ctypes.c_int
    lib.mxna_decode_block_v8.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int]
    lib.mxna_decode_block_v8.restype = ctypes.c_int
    return lib


def native_status() -> dict:
    lib = _native_v8()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


def _encode_block_native(lib, data, mode):
    cap = len(data) + len(data) // 2 + 262144
    out = ctypes.create_string_buffer(cap)
    n = lib.mxna_encode_block_v8(data, len(data), out, cap, _MODE_NUM[mode])
    if n < 0 or (n == 0 and len(data) > 0):
        raise ValidationError(f"neural-arith v8 native encode failed ({n})")
    return out.raw[:n]


def _decode_block_native(lib, payload, out_len):
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block_v8(payload, len(payload), out, out_len)
    if r != 0:
        raise ValidationError(
            f"neural-arith v8 native decode failed ({r}; corrupt)")
    return out.raw[:out_len]


_PATH_NAMES = {0: "ctx-bwt", 1: "lz", 2: "lzp+ctx-bwt"}


def encode_v8(data, mode="unified", parallel=False, workers=4,
              force_reference=False):
    if mode not in MODES:
        raise ValidationError(f"neural-arith v8 mode must be one of {MODES}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v8 input cap {MAX_INPUT_BYTES} exceeded")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v8()
    if lib is not None:
        if parallel and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                payloads = list(ex.map(
                    lambda b: _encode_block_native(lib, b, mode), blocks))
        else:
            payloads = [_encode_block_native(lib, b, mode) for b in blocks]
        engine = "native"
    else:
        payloads = [_encode_block_py(b, mode) for b in blocks]
        engine = "python-reference"
    out = bytearray()
    out += MAGIC
    out += struct.pack(">B", 8)
    out += struct.pack(">Q", len(data))
    out += hashlib.sha256(data).digest()
    out += struct.pack(">II", BLOCK_BYTES, len(blocks))
    for block, payload in zip(blocks, payloads):
        out += struct.pack(">II", len(block), len(payload))
        out += payload
    params = dict(PINNED)
    params.update({"mode": mode, "engine": engine,
                   "parallel": bool(parallel and len(blocks) > 1),
                   "blocks": len(blocks),
                   "segment_paths": [
                       _PATH_NAMES.get(p[0], "?") if p else "?"
                       for p in payloads],
                   "encode_seconds": round(time.perf_counter() - started, 4)})
    return bytes(out), params


def decode_v8(stream, params=None, force_reference=False):
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError(
            "neural-arith v8: bad magic (corrupt or wrong codec)")
    if stream[4] != 8:
        raise ValidationError(
            f"neural-arith v8: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v8: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or \
            n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v8: corrupt block framing")
    pos = 53
    lib = None if force_reference else _native_v8()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v8: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v8: corrupt block lengths")
        payload = stream[pos:pos + plen]
        pos += plen
        if blen == 0:
            continue
        if lib is not None:
            out += _decode_block_native(lib, payload, blen)
        else:
            out += _decode_block_py(payload, blen)
    if len(out) != total_len:
        raise ValidationError("neural-arith v8: length mismatch (corrupt)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith v8: SHA-256 mismatch (corrupt; refused)")
    return bytes(out)
