"""Neural-arith v10 — entropy-minimized ctx-BWT (v0.14.0 round).

Stephen's commission: address the superiority blocker (docs
ratio ~0% vs lzma6 basement, +3% needed), maximize performance,
minimize entropy redundancy in a truly lossless cyclic logic
system.

Honest frame: source entropy cannot be eliminated. Lossless
coding is lower-bounded by conditional entropy; the engineering
goal is minimizing redundancy = achieved bits/byte minus
measured conditional-entropy estimates. "Cyclic logic" is the
feedback architecture (inheritance genes, immune dictionary,
consolidation, adaptive correction) where each cycle's output
model primes the next, converging toward that bound. Measured
entropy/redundancy tables and cyclic convergence curves are in
docs/BENCHMARKS.md + docs/AUTOPOIETIC_CODEC.md.

Diagnosis (docs corpus): v9 fused tokens lose 0.4-0.6% ratio
vs v8 ctx symbols; v8 clustered-CDF ideal payload already
beats bz2 payload, but raw stored header (6-bit quanta tables
+ 3-bit selectors, 470 B at 64 KB / 1,218 B at 256 KB) eats
the win. Quanta sequence conditional entropy is only
~55 B (64 KB) / ~113 B (256 KB): the header was the redundancy.

v10 changes vs v8/v9:
- ctx-BWT symbolization (v8 MTF + zero-run symbols, ratio-best)
  with tuned cluster schedule (K12/W64 large, K6/W96 mid,
  K4/W128 small).
- Entropy-coded header: quanta context-freq tables stored as
  quanta under an adaptive exact-prev rANS model, quanta under
  those tables, selectors adaptive exact-prev (356 B at docs
  64 KB vs ~470 B raw), replacing raw packed tables/selectors.
- 8 checkpoint chains, packed LF walk (jump pointers measured
  slower on ctx path: build cost dominates), uint8 rANS alias.
- Screened LZP / LZ / dictionary-primed paths by actual size,
  as v9 unified.

Exact lossless, integer deterministic, pure-Python reference
bit-exact with native C, v1-v9 legacy decode via registry,
corruption refused.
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
from . import neural_arith8 as _v8
from . import neural_arith9 as _v9
from .neural_arith3 import BLOCK_BYTES, MAGIC, MAX_INPUT_BYTES

MODES = ("unified", "bwt", "lzp-bwt", "lz", "dict")
_MODE_NUM = {"unified": 0, "bwt": 1, "lzp-bwt": 2, "lz": 3, "dict": 4}
PINNED = {
    "format_version": 10,
    "model": "entropy-minimized-ctx-bwt-v10",
    "paths": "per-segment screened actual-size choice: ctx-BWT "
             "clustered-CDF rANS with entropy-coded header vs "
             "LZP-prefilter+ctx-BWT (screened) vs SA-candidate "
             "DP LZ (screened); dictionary-primed LZ when "
             "dictionary supplied",
    "symbolization": "MTF index + zero-run symbols, clustered "
                     "CDF tables (6-bit quanta), quanta+selectors "
                     "under adaptive order-1 rANS header model",
    "segment_bytes": BLOCK_BYTES,
    "block_bytes": BLOCK_BYTES,
}
CHAINS = 8
STREAMS = 8
RANS_L = 1 << 23
CLUSTER_ITERS = 12
HEADER_NCTX = 64 + 12         # freqq/quanta exact-prev + selector prev
HEADER_RENORM = 8
HEADER_INC = 4


def _kw_for(nsyms: int):
    if nsyms >= 98304:
        return 12, 64
    if nsyms >= 16384:
        return 6, 96
    if nsyms >= 4096:
        return 4, 128
    return 1, 128


def _cluster(syms, alpha, k_clusters, window):
    """Integer deterministic clustering (v8 algorithm, tuned
    schedule). Returns (qt, assign)."""
    nsyms = len(syms)
    nwin = (nsyms + window - 1) // window
    win_sparse = []
    for w in range(nwin):
        counts = {}
        for sym in syms[w * window:(w + 1) * window]:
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
            qt[k] = [_v8._quantize_q6(pf) for pf in proto[k]]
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
        qt[k] = [_v8._quantize_q6(pf) for pf in proto[k]]
    return qt, assign


class _Adaptive:
    """Adaptive rANS model, identical in C. Contexts with
    per-context alphabet; counts init 1, increment HEADER_INC,
    dirty contexts renormalized every HEADER_RENORM symbols."""

    def __init__(self, alphas):
        self.alpha = list(alphas)
        self.counts = [[1] * 64 for _ in alphas]
        self.freq = [[0] * 64 for _ in alphas]
        self.cum = [[0] * 65 for _ in alphas]
        self.dirty = set(range(len(alphas)))
        self.index = 0

    def _normalize(self, c):
        a = self.alpha[c]
        total = sum(self.counts[c][:a]) or 1
        scale = ((4096 - a) << 20) // total
        freq = self.freq[c]
        ssum = 0
        for i in range(a):
            f = 1 + ((self.counts[c][i] * scale) >> 20)
            freq[i] = f
            ssum += f
        if ssum > 4096:
            excess = ssum - 4096
            for i in range(a):
                if excess <= 0:
                    break
                dec = (excess * freq[i]) // ssum
                if dec > freq[i] - 1:
                    dec = freq[i] - 1
                freq[i] -= dec
                excess -= dec
            for i in range(a):
                if excess <= 0:
                    break
                if freq[i] > 1:
                    freq[i] -= 1
                    excess -= 1
        elif ssum < 4096:
            bi = max(range(a), key=lambda i: (self.counts[c][i], -i))
            freq[bi] += 4096 - ssum
        run = 0
        for i in range(a):
            self.cum[c][i] = run
            run += freq[i]
        self.cum[c][a] = 4096

    def _renorm_dirty(self):
        for c in sorted(self.dirty):
            self._normalize(c)
        self.dirty = set()

    def record(self, ctx, sym):
        if self.index % HEADER_RENORM == 0:
            self._renorm_dirty()
        rec = (self.freq[ctx][sym], self.cum[ctx][sym])
        self.counts[ctx][sym] += HEADER_INC
        self.dirty.add(ctx)
        self.index += 1
        return rec

    def decode_sym(self, ctx, slot):
        if self.index % HEADER_RENORM == 0:
            self._renorm_dirty()
        a = self.alpha[ctx]
        return bisect.bisect_right(self.cum[ctx][:a + 1], slot) - 1

    def adapt(self, ctx, sym):
        self.counts[ctx][sym] += HEADER_INC
        self.dirty.add(ctx)
        self.index += 1


def _header_encode(qt, assign, alpha):
    """Two-pass header: quanta context-freq tables (4 contexts,
    prev_q >> 4) stored as quanta under an adaptive exact-prev
    model, then quanta under those tables, then selectors
    under an adaptive exact-prev model. One rANS stream."""
    k = len(qt)
    flat = [q for row in qt for q in row]
    # context freq quanta for quanta coding
    ctxcnt = [[0] * 64 for _ in range(4)]
    prev_q = 63
    for q in flat:
        ctxcnt[prev_q >> 4][q] += 1
        prev_q = q
    freqq = []
    for c in range(4):
        tot = sum(ctxcnt[c]) or 1
        freqq += [_v8._quantize_q6(ctxcnt[c][s] * 4096 // tot)
                  for s in range(64)]
    recs = []
    model = _Adaptive([64] * 64)
    prev = 63
    for v in freqq:
        recs.append(model.record(prev, v))
        prev = v
    tables = [_v8._freq_from_q(freqq[c * 64:(c + 1) * 64], 64)
              for c in range(4)]
    prev_q = 63
    for q in flat:
        freq, cum = tables[prev_q >> 4]
        recs.append((freq[q], cum[q]))
        prev_q = q
    sel_model = _Adaptive([k] * 12)
    prev_sel = 0
    for sel in assign:
        recs.append(sel_model.record(prev_sel, sel))
        prev_sel = sel
    buf = bytearray()
    x = RANS_L
    for f, cum in reversed(recs):
        xmax = ((RANS_L >> 12) << 8) * f
        while x >= xmax:
            buf.append(x & 0xFF)
            x >>= 8
        x = ((x // f) << 12) + (x % f) + cum
    return struct.pack("<I", x) + bytes(buf[::-1])


def _header_decode(data, k, alpha, nwin):
    if len(data) < 4:
        raise ValidationError("neural-arith v10: truncated header")
    x = struct.unpack_from("<I", data, 0)[0]
    stream = data[4:]
    spos = [0]

    def step(freq, cum, sym):
        nonlocal x
        x = freq[sym] * (x >> 12) + ((x & 4095) - cum[sym])
        while x < RANS_L:
            byte = stream[spos[0]] if spos[0] < len(stream) else 0
            spos[0] += 1
            x = (x << 8) | byte

    model = _Adaptive([64] * 64)
    freqq = []
    prev = 63
    for _ in range(4 * 64):
        sym = model.decode_sym(prev, x & 4095)
        if sym >= 64:
            raise ValidationError("neural-arith v10: bad header quantum")
        step(model.freq[prev], model.cum[prev], sym)
        model.adapt(prev, sym)
        freqq.append(sym)
        prev = sym
    tables = [_v8._freq_from_q(freqq[c * 64:(c + 1) * 64], 64)
              for c in range(4)]
    qt = []
    prev_q = 63
    for _ in range(k):
        row = []
        for _ in range(alpha):
            freq, cum = tables[prev_q >> 4]
            sym = bisect.bisect_right(cum, x & 4095) - 1
            if sym >= 64:
                raise ValidationError("neural-arith v10: bad quantum")
            step(freq, cum, sym)
            row.append(sym)
            prev_q = sym
        qt.append(row)
    sel_model = _Adaptive([k] * 12)
    assign = []
    prev_sel = 0
    for _ in range(nwin):
        sym = sel_model.decode_sym(prev_sel, x & 4095)
        if sym >= k:
            raise ValidationError("neural-arith v10: bad selector")
        step(sel_model.freq[prev_sel], sel_model.cum[prev_sel], sym)
        sel_model.adapt(prev_sel, sym)
        assign.append(sym)
        prev_sel = sym
    return qt, assign


def _ctx_encode_py(data, sa, rank):
    n = len(data)
    symbols, present = _v8._symbolize(data, sa)
    alpha = len(present) + 1
    nsyms = len(symbols)
    k, window = _kw_for(nsyms)
    qt, assign = _cluster(symbols, alpha, k, window)
    tables = [_v8._freq_from_q(qt[i], alpha) for i in range(k)]
    header = _header_encode(qt, assign, alpha)
    out = bytearray()
    chunk = max(1, (n + CHAINS - 1) // CHAINS)
    for c in range(CHAINS):
        end = min((c + 1) * chunk, n)
        out += struct.pack("<I", rank[end])
    bitmap = bytearray(33)
    for v in present:
        bitmap[v >> 3] |= 1 << (v & 7)
    out += bitmap
    out += struct.pack("<II", nsyms, len(header))
    out += header
    bufs = [bytearray() for _ in range(STREAMS)]
    states = [0] * STREAMS
    for s in range(STREAMS):
        x = RANS_L
        i = nsyms - 1 - ((nsyms - 1 - s) & (STREAMS - 1)) if nsyms else -1
        while i >= 0:
            freq, cum = tables[assign[i // window]]
            sym = symbols[i]
            f = freq[sym]
            xmax = ((RANS_L >> 12) << 8) * f
            while x >= xmax:
                bufs[s].append(x & 0xFF)
                x >>= 8
            x = ((x // f) << 12) + (x % f) + cum[sym]
            i -= STREAMS
        states[s] = x
    for s in range(STREAMS):
        out += struct.pack("<I", len(bufs[s]))
    for s in range(STREAMS):
        out += struct.pack("<I", states[s])
    for s in range(STREAMS):
        out += bufs[s][::-1]
    return bytes(out)


def _ctx_decode_py(payload, out_len):
    n = out_len
    m = n + 1
    if len(payload) < CHAINS * 4 + 33 + 8:
        raise ValidationError("neural-arith v10: truncated ctx payload")
    checkpoints = [struct.unpack_from("<I", payload, c * 4)[0]
                   for c in range(CHAINS)]
    bitmap = payload[CHAINS * 4:CHAINS * 4 + 33]
    present = [v for v in range(257) if bitmap[v >> 3] & (1 << (v & 7))]
    if not present or present[0] != 0:
        raise ValidationError("neural-arith v10: bitmap missing sentinel")
    alpha = len(present) + 1
    p = CHAINS * 4 + 33
    nsyms, header_len = struct.unpack_from("<II", payload, p)
    p += 8
    if nsyms > 2 * m + 16:
        raise ValidationError("neural-arith v10: symbol count out of range")
    k, window = _kw_for(nsyms)
    nwin = (nsyms + window - 1) // window
    if p + header_len > len(payload):
        raise ValidationError("neural-arith v10: truncated header")
    qt, assign = _header_decode(payload[p:p + header_len], k, alpha, nwin)
    p += header_len
    tables = [_v8._freq_from_q(qt[i], alpha) for i in range(k)]
    if len(payload) - p < STREAMS * 8:
        raise ValidationError("neural-arith v10: truncated streams")
    lens = [struct.unpack_from("<I", payload, p + 4 * s)[0]
            for s in range(STREAMS)]
    p += 4 * STREAMS
    state = [struct.unpack_from("<I", payload, p + 4 * s)[0]
             for s in range(STREAMS)]
    p += 4 * STREAMS
    strm = []
    for s in range(STREAMS):
        if p + lens[s] > len(payload):
            raise ValidationError("neural-arith v10: truncated stream data")
        strm.append(payload[p:p + lens[s]])
        p += lens[s]
    if p != len(payload):
        raise ValidationError("neural-arith v10: payload length mismatch")
    spos = [0] * STREAMS
    symbols = [0] * nsyms
    for i in range(nsyms):
        freq, cum = tables[assign[i // window]]
        s = i & (STREAMS - 1)
        x = state[s]
        sym = bisect.bisect_right(cum, x & 4095) - 1
        if sym >= alpha:
            raise ValidationError("neural-arith v10: symbol out of range")
        x = freq[sym] * (x >> 12) + ((x & 4095) - cum[sym])
        while x < RANS_L:
            byte = strm[s][spos[s]] if spos[s] < lens[s] else 0
            spos[s] += 1
            x = (x << 8) | byte
        state[s] = x
        symbols[i] = sym
    # inverse MTF + zero-run
    lst = list(range(len(present)))
    lidx = []
    counts = [0] * len(present)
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
                    raise ValidationError("neural-arith v10: run overflow")
            if len(lidx) + run > m:
                raise ValidationError("neural-arith v10: run overflow")
            ch0 = lst[0]
            counts[ch0] += run
            lidx.extend([ch0] * run)
        else:
            pp = sym - 1
            if pp >= len(present) or len(lidx) >= m:
                raise ValidationError("neural-arith v10: MTF index invalid")
            ch = lst[pp]
            lidx.append(ch)
            counts[ch] += 1
            del lst[pp]
            lst.insert(0, ch)
    if len(lidx) != m:
        raise ValidationError("neural-arith v10: L column length mismatch")
    if counts[0] != 1:
        raise ValidationError("neural-arith v10: sentinel count invalid")
    starts = []
    acc = 0
    for v in range(len(present)):
        starts.append(acc)
        acc += counts[v]
    occ = [0] * len(present)
    lf = [0] * m
    for i2, v in enumerate(lidx):
        lf[i2] = starts[v] + occ[v]
        occ[v] += 1
    out = bytearray(n)
    chunk = max(1, (n + CHAINS - 1) // CHAINS)
    for c in range(CHAINS):
        start = min(c * chunk, n)
        end = min((c + 1) * chunk, n)
        idx = checkpoints[c]
        if idx >= m:
            raise ValidationError("neural-arith v10: checkpoint out of range")
        pos = end - 1
        while pos >= start:
            v = present[lidx[idx]]
            if v < 1:
                raise ValidationError("neural-arith v10: sentinel in walk")
            out[pos] = v - 1
            idx = lf[idx]
            pos -= 1
    return bytes(out)


def _encode_block_py(data, mode, dictionary=None, dictionary_version=0):
    if not data:
        return b"\x00", {"path": "empty"}
    if mode == "dict":
        if not dictionary:
            raise ValidationError("neural-arith v10 dict mode requires "
                                  "a dictionary")
        payload = _v9._dict_lz_encode_py(data, dictionary)
        header = (bytes([3]) + bytes.fromhex(_v9.dictionary_id(dictionary))
                  + struct.pack("<II", int(dictionary_version),
                                len(dictionary)))
        return header + payload, {"path": "dict-lz"}
    sa, rank, lcp = _v8._sa_rank_lcp(data)
    if mode == "bwt":
        return bytes([0]) + _ctx_encode_py(data, sa, rank), {"path": "ctx-bwt"}
    if mode == "lz":
        return bytes([1]) + _v7._lz_encode_py(data, sa, rank, lcp), \
            {"path": "lz"}
    if mode == "lzp-bwt":
        transformed = _v8.lzp_encode(data)
        tsa, trank, _ = _v8._sa_rank_lcp(transformed)
        return (bytes([2]) + struct.pack("<I", len(transformed))
                + _ctx_encode_py(transformed, tsa, trank)), \
            {"path": "lzp+ctx-bwt"}
    best = bytes([0]) + _ctx_encode_py(data, sa, rank)
    best_info = {"path": "ctx-bwt"}
    if dictionary:
        dpayload = _v9._dict_lz_encode_py(data, dictionary)
        header = (bytes([3]) + bytes.fromhex(_v9.dictionary_id(dictionary))
                  + struct.pack("<II", int(dictionary_version),
                                len(dictionary)))
        cand = header + dpayload
        if len(cand) < len(best):
            best, best_info = cand, {"path": "dict-lz"}
    if len(data) >= 32768:
        transformed = _v8.lzp_encode(data)
        if len(transformed) < 0.80 * len(data):
            tsa, trank, _ = _v8._sa_rank_lcp(transformed)
            cand = (bytes([2]) + struct.pack("<I", len(transformed))
                    + _ctx_encode_py(transformed, tsa, trank))
            if len(cand) < len(best):
                best, best_info = cand, {"path": "lzp+ctx-bwt"}
    mean_match = _v7._sample_mean_match(data, sa, rank, lcp)
    if 24 < mean_match <= 256 and len(best) * 4 >= len(data):
        cand = bytes([1]) + _v7._lz_encode_py(data, sa, rank, lcp)
        if len(cand) < len(best):
            best, best_info = cand, {"path": "lz"}
    return best, best_info


def _decode_block_py(payload, out_len, dictionary=None,
                     dictionary_version=None):
    if out_len == 0:
        return b""
    if not payload:
        raise ValidationError("neural-arith v10: empty segment")
    path = payload[0]
    if path == 0:
        return _ctx_decode_py(payload[1:], out_len)
    if path == 1:
        return _v7._lz_decode_py(payload[1:], out_len)
    if path == 2:
        if len(payload) < 5:
            raise ValidationError("neural-arith v10: truncated lzp segment")
        tlen = struct.unpack_from("<I", payload, 1)[0]
        if tlen > 2 * out_len + 64:
            raise ValidationError("neural-arith v10: lzp length out of range")
        transformed = _ctx_decode_py(payload[5:], tlen)
        return _v8.lzp_decode(transformed, out_len)
    if path == 3:
        return _v9._decode_block_py(payload, out_len, dictionary,
                                    dictionary_version)
    raise ValidationError("neural-arith v10: bad segment path")


# ---------------- native accelerator ----------------
_NATIVE_V10_CACHE = {"lib": None, "checked": False}


def _native_v10():
    if _NATIVE_V10_CACHE["checked"]:
        return _NATIVE_V10_CACHE["lib"]
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v10"):
        _NATIVE_V10_CACHE.update(lib=None, checked=True)
        return None
    lib.mxna_encode_block_v10.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p]
    lib.mxna_encode_block_v10.restype = ctypes.c_int
    lib.mxna_decode_block_v10.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.mxna_decode_block_v10.restype = ctypes.c_int
    _NATIVE_V10_CACHE.update(lib=lib, checked=True)
    return lib


def native_status() -> dict:
    lib = _native_v10()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


def _encode_block_native(lib, data, mode, dictionary=None,
                         dictionary_version=0):
    cap = len(data) + len(data) // 2 + 262144
    out = ctypes.create_string_buffer(cap)
    n = lib.mxna_encode_block_v10(
        data, len(data), out, cap, _MODE_NUM[mode],
        dictionary or b"", len(dictionary or b""),
        int(dictionary_version),
        bytes.fromhex(_v9.dictionary_id(dictionary))
        if dictionary else b"\x00" * 8)
    if n < 0 or (n == 0 and len(data) > 0):
        raise ValidationError(f"neural-arith v10 native encode failed ({n})")
    return out.raw[:n], {}


def _decode_block_native(lib, payload, out_len, dictionary=None,
                         dictionary_version=None):
    if payload[:1] == b"\x03":
        if len(payload) < 17 or dictionary is None or \
                payload[1:9].hex() != _v9.dictionary_id(dictionary):
            raise ValidationError(
                "neural-arith v10: segment requires immune dictionary; "
                "missing or mismatched dictionary (refused, never "
                "silently wrong)")
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block_v10(
        payload, len(payload), out, out_len,
        dictionary or b"", len(dictionary or b""),
        -1 if dictionary_version is None else int(dictionary_version))
    if r == -4:
        raise ValidationError(
            "neural-arith v10: segment requires immune dictionary; "
            "missing or mismatched dictionary (refused, never "
            "silently wrong)")
    if r != 0:
        raise ValidationError(
            f"neural-arith v10 native decode failed ({r}; corrupt)")
    return out.raw[:out_len]


_PATH_NAMES = {0: "ctx-bwt", 1: "lz", 2: "lzp+ctx-bwt", 3: "dict-lz"}


def encode_v10(data, mode="unified", parallel=False, workers=4,
               force_reference=False, dictionary=None,
               dictionary_version=0, genes=None, inherit=True,
               cluster_iters=None, select=True):
    if mode not in MODES:
        raise ValidationError(f"neural-arith v10 mode must be one of {MODES}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v10 input cap {MAX_INPUT_BYTES} exceeded")
    if dictionary is not None and len(dictionary) > _v9.MAX_DICTIONARY_BYTES:
        raise ValidationError(
            f"neural-arith v10 dictionary cap "
            f"{_v9.MAX_DICTIONARY_BYTES} exceeded")
    if mode == "dict" and not dictionary:
        raise ValidationError("neural-arith v10 dict mode requires dictionary")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v10()
    payloads, infos = [], []
    if lib is not None:
        engine = "native"
        if parallel and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                results = list(ex.map(
                    lambda b: _encode_block_native(
                        lib, b, mode, dictionary, dictionary_version),
                    blocks))
            payloads = [r[0] for r in results]
            infos = [r[1] for r in results]
        else:
            for b in blocks:
                payload, info = _encode_block_native(
                    lib, b, mode, dictionary, dictionary_version)
                payloads.append(payload)
                infos.append(info)
    else:
        engine = "python-reference"
        for b in blocks:
            payload, info = _encode_block_py(b, mode, dictionary,
                                             dictionary_version)
            payloads.append(payload)
            infos.append(info)
    out = bytearray()
    out += MAGIC
    out += struct.pack(">B", 10)
    out += struct.pack(">Q", len(data))
    out += hashlib.sha256(data).digest()
    out += struct.pack(">II", BLOCK_BYTES, len(blocks))
    for block, payload in zip(blocks, payloads):
        out += struct.pack(">II", len(block), len(payload))
        out += payload
    params = dict(PINNED)
    params.update({
        "mode": mode, "engine": engine,
        "parallel": bool(parallel and len(blocks) > 1),
        "blocks": len(blocks),
        "segment_paths": [_PATH_NAMES.get(p[0], "?") if p else "?"
                          for p in payloads],
        "encode_seconds": round(time.perf_counter() - started, 4)})
    if dictionary:
        params["dictionary_id"] = _v9.dictionary_id(dictionary)
        params["dictionary_version"] = int(dictionary_version)
        params["dictionary_bytes"] = len(dictionary)
    return bytes(out), params


def decode_v10(stream, params=None, force_reference=False,
               dictionary=None, dictionary_version=None):
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError(
            "neural-arith v10: bad magic (corrupt or wrong codec)")
    if stream[4] != 10:
        raise ValidationError(
            f"neural-arith v10: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v10: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or \
            n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v10: corrupt block framing")
    if dictionary is None and params and params.get("_dictionary_bytes"):
        dictionary = params["_dictionary_bytes"]
    if dictionary_version is None and params and \
            params.get("dictionary_version") is not None and dictionary:
        dictionary_version = params["dictionary_version"]
    pos = 53
    lib = None if force_reference else _native_v10()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v10: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v10: corrupt block lengths")
        payload = stream[pos:pos + plen]
        pos += plen
        if blen == 0:
            continue
        if lib is not None:
            out += _decode_block_native(lib, payload, blen, dictionary,
                                        dictionary_version)
        else:
            out += _decode_block_py(payload, blen, dictionary,
                                    dictionary_version)
    if len(out) != total_len:
        raise ValidationError("neural-arith v10: length mismatch (corrupt)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith v10: SHA-256 mismatch (corrupt; refused)")
    return bytes(out)
