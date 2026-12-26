"""Neural-arith v11 — fused-ctx BWT (v0.15.0 decode lever).

Stephen's commission: parallel inverse-MTF keeping ctx ratio —
decode superiority (>=1.25x lzma6 median at 256 KB both corpora)
with ratio loss <0.2%, under the peak-performance constraint: no
metric regresses below its historical peak without measured
justification and a preserved peak path.

Design: fused (zero-run, literal) tokens like v9 (~0.39
tokens/byte vs ~0.61 ctx symbols/byte) but with the v10
ratio machinery that v9 lacked:
- finer classes (run exact <=15, literal MTF index exact <=31)
  cutting raw extra bits ~60% vs v9 classes;
- factorized clustered CDF tables stored in the v10
  entropy-coded header (quanta + selectors under adaptive rANS),
  not v9's raw packed tables/selectors;
- 14-bit rANS precision: freq-floor waste over the 836-token
  alphabet drops from 20% to 5% of probability mass (the main
  v9-style ratio leak at this alphabet size);
- decoder: fused per-window rANS+expansion, two-level alias
  (4096 coarse entries + adjust), 32-byte SIMD MTF head in
  native code, uint8 L column + memset runs, packed LF walk.

Peak preservation: the v10 ctx-BWT path remains segment path 4
and explicit ``ctx`` mode; ``unified`` selects fused vs ctx by
actual size below 64 KB and keeps dict/LZP/LZ actual-size
screens. The native ctx decoder was also sped up in place
(fused window decode+expansion, SIMD MTF): legacy v10 streams
decode faster, format and bytes unchanged.

Exact lossless, integer deterministic, pure-Python reference
bit-exact with native C, v1-v10 legacy decode via registry,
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
from . import neural_arith10 as _v10
from .neural_arith3 import BLOCK_BYTES, MAGIC, MAX_INPUT_BYTES

MODES = ("unified", "bwt", "lzp-bwt", "lz", "dict", "ctx")
_MODE_NUM = {"unified": 0, "bwt": 1, "lzp-bwt": 2, "lz": 3,
             "dict": 4, "ctx": 5}
PINNED = {
    "format_version": 11,
    "model": "fused-ctx-bwt-v11",
    "paths": "per-segment screened actual-size choice: fused-ctx "
             "BWT (14-bit rANS, entropy-coded header) vs ctx-BWT "
             "v10 (peak-ratio path, actual-size below 64 KB) vs "
             "LZP-prefilter+fused (screened) vs SA-candidate DP "
             "LZ (screened); dictionary-primed LZ when supplied",
    "symbolization": "fused (zero-run class x literal class) "
                     "tokens, run exact <=15, literal exact <=31, "
                     "factorized clustered CDF tables (6-bit "
                     "quanta) in entropy-coded header, extra bits "
                     "side stream",
    "segment_bytes": BLOCK_BYTES,
    "block_bytes": BLOCK_BYTES,
}
CHAINS = 8
STREAMS = 8
NRC = 22
NLC = 38
ALPHA = NRC * NLC
PREC = 16384
PREC_SHIFT = 14
RANS_L = 1 << 23
QW6 = _v8.QW6


def _kw_for(ntoks: int):
    if ntoks >= 49152:
        return 12, 64
    if ntoks >= 16384:
        return 8, 128
    return 4, 128


def _run_class(run: int) -> int:
    if run <= 15:
        return run
    if run <= 23:
        return 16
    if run <= 31:
        return 17
    if run <= 47:
        return 18
    if run <= 79:
        return 19
    if run <= 143:
        return 20
    return 21


def _lit_class(lit: int) -> int:
    if lit < 0:
        return 37
    if lit <= 31:
        return lit
    if lit <= 39:
        return 32
    if lit <= 47:
        return 33
    if lit <= 63:
        return 34
    if lit <= 95:
        return 35
    return 36


class _BitWriter:
    def __init__(self):
        self.out = bytearray()
        self.acc = 0
        self.nbits = 0

    def write(self, val: int, bits: int):
        self.acc |= (val & ((1 << bits) - 1)) << self.nbits
        self.nbits += bits
        while self.nbits >= 8:
            self.out.append(self.acc & 0xFF)
            self.acc >>= 8
            self.nbits -= 8

    def finish(self) -> bytes:
        if self.nbits:
            self.out.append(self.acc & 0xFF)
            self.acc = 0
            self.nbits = 0
        return bytes(self.out)


class _BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.acc = 0
        self.nbits = 0

    def read(self, bits: int) -> int:
        while self.nbits < bits:
            if self.pos >= len(self.data):
                raise ValidationError(
                    "neural-arith v11: truncated extra bits")
            self.acc |= self.data[self.pos] << self.nbits
            self.pos += 1
            self.nbits += 8
        val = self.acc & ((1 << bits) - 1)
        self.acc >>= bits
        self.nbits -= bits
        return val


def _tokenize(data: bytes, sa):
    n = len(data)
    m = n + 1
    seen = {0}
    L = [0] * m
    for i, p in enumerate(sa):
        pp = p - 1
        if pp < 0:
            pp = m - 1
        v = 0 if pp == n else data[pp] + 1
        L[i] = v
        seen.add(v)
    present = sorted(seen)
    lst = list(present)
    posidx = {v: i for i, v in enumerate(lst)}
    tokens = []
    run = 0
    for ch in L:
        p = posidx[ch]
        if p == 0:
            run += 1
            continue
        tokens.append((run, p))
        run = 0
        del lst[p]
        lst.insert(0, ch)
        for q in range(p + 1):
            posidx[lst[q]] = q
    if run:
        tokens.append((run, -1))
    return tokens, present


def _extra_write(bw: _BitWriter, run: int, lit: int):
    if 16 <= run <= 23:
        bw.write(run - 16, 3)
    elif 24 <= run <= 31:
        bw.write(run - 24, 3)
    elif 32 <= run <= 47:
        bw.write(run - 32, 4)
    elif 48 <= run <= 79:
        bw.write(run - 48, 5)
    elif 80 <= run <= 143:
        bw.write(run - 80, 6)
    elif run > 143:
        v = run - 144
        while True:
            if v < 128:
                bw.write(v, 8)
                break
            bw.write((v & 127) | 128, 8)
            v >>= 7
    if lit >= 96:
        bw.write(lit - 96, 8)
    elif lit >= 64:
        bw.write(lit - 64, 5)
    elif lit >= 48:
        bw.write(lit - 48, 4)
    elif lit >= 40:
        bw.write(lit - 40, 3)
    elif lit >= 32:
        bw.write(lit - 32, 3)


def _extra_read(br: _BitReader, rclass: int, lclass: int):
    if rclass <= 15:
        run = rclass
    elif rclass == 16:
        run = 16 + br.read(3)
    elif rclass == 17:
        run = 24 + br.read(3)
    elif rclass == 18:
        run = 32 + br.read(4)
    elif rclass == 19:
        run = 48 + br.read(5)
    elif rclass == 20:
        run = 80 + br.read(6)
    else:
        v = 0
        shift = 0
        while True:
            b = br.read(8)
            v |= (b & 127) << shift
            shift += 7
            if not (b & 128):
                break
            if shift > 28:
                raise ValidationError(
                    "neural-arith v11: run varint overflow")
        run = 144 + v
    if lclass <= 31:
        lit = lclass
    elif lclass == 32:
        lit = 32 + br.read(3)
    elif lclass == 33:
        lit = 40 + br.read(3)
    elif lclass == 34:
        lit = 48 + br.read(4)
    elif lclass == 35:
        lit = 64 + br.read(5)
    elif lclass == 36:
        lit = 96 + br.read(8)
    else:
        lit = -1
    return run, lit


def _freq_from_weights(weights):
    """14-bit deterministic freq reconstruction; identical in C."""
    alpha = len(weights)
    wsum = sum(weights)
    freq = [1 + (PREC - alpha) * w // wsum for w in weights]
    total = sum(freq)
    if total > PREC:
        excess = total - PREC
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
    elif total < PREC:
        bi = max(range(alpha), key=lambda s: (weights[s], -s))
        freq[bi] += PREC - total
    cum = [0] * (alpha + 1)
    run = 0
    for s in range(alpha):
        cum[s] = run
        run += freq[s]
    cum[alpha] = PREC
    return freq, cum


def _cluster(syms, k_clusters, window):
    """Factorized integer clustering; identical in C."""
    ntoks = len(syms)
    nwin = (ntoks + window - 1) // window
    win_rc = []
    win_lc = []
    for w in range(nwin):
        rc = [0] * NRC
        lc = [0] * NLC
        for sym in syms[w * window:(w + 1) * window]:
            rc[sym // NLC] += 1
            lc[sym % NLC] += 1
        win_rc.append(rc)
        win_lc.append(lc)
    proto_r = []
    proto_l = []
    for k in range(k_clusters):
        w = k * nwin // k_clusters
        tot = sum(win_rc[w]) or 1
        proto_r.append([c * 4096 // tot for c in win_rc[w]])
        proto_l.append([c * 4096 // tot for c in win_lc[w]])
    assign = [0] * nwin
    qt_r = [[63] * NRC for _ in range(k_clusters)]
    qt_l = [[63] * NLC for _ in range(k_clusters)]
    for _ in range(12):
        for k in range(k_clusters):
            qt_r[k] = [_v8._quantize_q6(p) for p in proto_r[k]]
            qt_l[k] = [_v8._quantize_q6(p) for p in proto_l[k]]
        for w in range(nwin):
            best = None
            bk = 0
            for k in range(k_clusters):
                cost = sum(c * q for c, q in zip(win_rc[w], qt_r[k]))
                cost += sum(c * q for c, q in zip(win_lc[w], qt_l[k]))
                if best is None or cost < best:
                    best, bk = cost, k
            assign[w] = bk
        sum_r = [[0] * NRC for _ in range(k_clusters)]
        sum_l = [[0] * NLC for _ in range(k_clusters)]
        for w in range(nwin):
            k = assign[w]
            for i in range(NRC):
                sum_r[k][i] += win_rc[w][i]
            for i in range(NLC):
                sum_l[k][i] += win_lc[w][i]
        for k in range(k_clusters):
            tot = sum(sum_r[k])
            if tot:
                proto_r[k] = [v * 4096 // tot for v in sum_r[k]]
                proto_l[k] = [v * 4096 // tot for v in sum_l[k]]
    for k in range(k_clusters):
        qt_r[k] = [_v8._quantize_q6(p) for p in proto_r[k]]
        qt_l[k] = [_v8._quantize_q6(p) for p in proto_l[k]]
    return qt_r, qt_l, assign


def _fused_encode_py(data, sa, rank):
    n = len(data)
    tokens, present = _tokenize(data, sa)
    if len(present) > 256:
        return None
    bw = _BitWriter()
    syms = []
    for run, lit in tokens:
        syms.append(_run_class(run) * NLC + _lit_class(lit))
        _extra_write(bw, run, lit)
    extra = bw.finish()
    ntoks = len(syms)
    k, window = _kw_for(ntoks)
    qt_r, qt_l, assign = _cluster(syms, k, window)
    qt_flat = [qt_r[i] + qt_l[i] for i in range(k)]
    header = _v10._header_encode(qt_flat, assign, NRC + NLC)
    tables = []
    for i in range(k):
        weights = [QW6[qt_r[i][r]] * QW6[qt_l[i][l]]
                   for r in range(NRC) for l in range(NLC)]
        tables.append(_freq_from_weights(weights))
    out = bytearray()
    chunk = max(1, (n + CHAINS - 1) // CHAINS)
    for c in range(CHAINS):
        end = min((c + 1) * chunk, n)
        out += struct.pack("<I", rank[end])
    bitmap = bytearray(33)
    for v in present:
        bitmap[v >> 3] |= 1 << (v & 7)
    out += bitmap
    out += struct.pack("<III", ntoks, len(extra), len(header))
    out += header
    bufs = [bytearray() for _ in range(STREAMS)]
    states = [0] * STREAMS
    for s in range(STREAMS):
        x = RANS_L
        i = ntoks - 1 - ((ntoks - 1 - s) & (STREAMS - 1)) if ntoks else -1
        while i >= 0:
            freq, cum = tables[assign[i // window]]
            sym = syms[i]
            f = freq[sym]
            xmax = ((RANS_L >> PREC_SHIFT) << 8) * f
            while x >= xmax:
                bufs[s].append(x & 0xFF)
                x >>= 8
            x = ((x // f) << PREC_SHIFT) + (x % f) + cum[sym]
            i -= STREAMS
        states[s] = x
    for s in range(STREAMS):
        out += struct.pack("<I", len(bufs[s]))
    for s in range(STREAMS):
        out += struct.pack("<I", states[s])
    for s in range(STREAMS):
        out += bufs[s][::-1]
    out += extra
    return bytes(out)


def _fused_decode_py(payload, out_len):
    n = out_len
    m = n + 1
    if len(payload) < CHAINS * 4 + 33 + 12:
        raise ValidationError("neural-arith v11: truncated fused payload")
    checkpoints = [struct.unpack_from("<I", payload, c * 4)[0]
                   for c in range(CHAINS)]
    bitmap = payload[CHAINS * 4:CHAINS * 4 + 33]
    present = [v for v in range(257) if bitmap[v >> 3] & (1 << (v & 7))]
    if not present or len(present) > 256 or present[0] != 0:
        raise ValidationError("neural-arith v11: bitmap invalid")
    p = CHAINS * 4 + 33
    ntoks, extra_len, header_len = struct.unpack_from("<III", payload, p)
    p += 12
    if ntoks > m + 16:
        raise ValidationError("neural-arith v11: token count out of range")
    k, window = _kw_for(ntoks)
    nwin = (ntoks + window - 1) // window
    if p + header_len > len(payload):
        raise ValidationError("neural-arith v11: truncated header")
    qt_flat, assign = _v10._header_decode(
        payload[p:p + header_len], k, NRC + NLC, nwin)
    p += header_len
    tables = []
    for i in range(k):
        qr = qt_flat[i][:NRC]
        ql = qt_flat[i][NRC:]
        weights = [QW6[qr[r]] * QW6[ql[l]]
                   for r in range(NRC) for l in range(NLC)]
        tables.append(_freq_from_weights(weights))
    if len(payload) - p < STREAMS * 8 + extra_len:
        raise ValidationError("neural-arith v11: truncated streams")
    lens = [struct.unpack_from("<I", payload, p + 4 * s)[0]
            for s in range(STREAMS)]
    p += 4 * STREAMS
    state = [struct.unpack_from("<I", payload, p + 4 * s)[0]
             for s in range(STREAMS)]
    p += 4 * STREAMS
    strm = []
    for s in range(STREAMS):
        if p + lens[s] > len(payload):
            raise ValidationError("neural-arith v11: truncated stream data")
        strm.append(payload[p:p + lens[s]])
        p += lens[s]
    if p + extra_len != len(payload):
        raise ValidationError("neural-arith v11: payload length mismatch")
    extra = payload[p:p + extra_len]
    br = _BitReader(extra)
    spos = [0] * STREAMS
    syms = [0] * ntoks
    for i in range(ntoks):
        freq, cum = tables[assign[i // window]]
        s = i & (STREAMS - 1)
        x = state[s]
        sym = bisect.bisect_right(cum, x & (PREC - 1)) - 1
        if sym >= ALPHA:
            raise ValidationError("neural-arith v11: symbol out of range")
        x = freq[sym] * (x >> PREC_SHIFT) + ((x & (PREC - 1)) - cum[sym])
        while x < RANS_L:
            byte = strm[s][spos[s]] if spos[s] < lens[s] else 0
            spos[s] += 1
            x = (x << 8) | byte
        state[s] = x
        syms[i] = sym
    lst = list(range(len(present)))
    lidx = []
    counts = [0] * len(present)
    for sym in syms:
        run, lit = _extra_read(br, sym // NLC, sym % NLC)
        if run:
            if len(lidx) + run > m:
                raise ValidationError("neural-arith v11: run overflow")
            ch0 = lst[0]
            counts[ch0] += run
            lidx.extend([ch0] * run)
        if lit >= 0:
            if lit < 1 or lit >= len(present) or len(lidx) >= m:
                raise ValidationError("neural-arith v11: MTF index invalid")
            ch = lst[lit]
            lidx.append(ch)
            counts[ch] += 1
            del lst[lit]
            lst.insert(0, ch)
    if len(lidx) != m:
        raise ValidationError("neural-arith v11: L column length mismatch")
    if counts[0] != 1:
        raise ValidationError("neural-arith v11: sentinel count invalid")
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
            raise ValidationError("neural-arith v11: checkpoint out of range")
        pos = end - 1
        while pos >= start:
            v = present[lidx[idx]]
            if v < 1:
                raise ValidationError("neural-arith v11: sentinel in walk")
            out[pos] = v - 1
            idx = lf[idx]
            pos -= 1
    return bytes(out)


def _encode_block_py(data, mode, dictionary=None, dictionary_version=0):
    if not data:
        return b"\x00", {"path": "empty"}
    if mode == "dict":
        if not dictionary:
            raise ValidationError("neural-arith v11 dict mode requires "
                                  "a dictionary")
        payload = _v9._dict_lz_encode_py(data, dictionary)
        header = (bytes([3]) + bytes.fromhex(_v9.dictionary_id(dictionary))
                  + struct.pack("<II", int(dictionary_version),
                                len(dictionary)))
        return header + payload, {"path": "dict-lz"}
    sa, rank, lcp = _v8._sa_rank_lcp(data)
    if mode == "ctx":
        return bytes([4]) + _v10._ctx_encode_py(data, sa, rank), \
            {"path": "ctx-bwt"}
    if mode == "bwt":
        fused = _fused_encode_py(data, sa, rank)
        if fused is None:
            return bytes([4]) + _v10._ctx_encode_py(data, sa, rank), \
                {"path": "ctx-bwt"}
        return bytes([0]) + fused, {"path": "fused-ctx-bwt"}
    if mode == "lz":
        return bytes([1]) + _v7._lz_encode_py(data, sa, rank, lcp), \
            {"path": "lz"}
    if mode == "lzp-bwt":
        transformed = _v8.lzp_encode(data)
        tsa, trank, _ = _v8._sa_rank_lcp(transformed)
        fused = _fused_encode_py(transformed, tsa, trank)
        if fused is None:
            payload = _v10._ctx_encode_py(transformed, tsa, trank)
            return (bytes([2]) + struct.pack(
                "<I", len(transformed) | 0x80000000) + payload), \
                {"path": "lzp+ctx-bwt"}
        return (bytes([2]) + struct.pack("<I", len(transformed))
                + fused), {"path": "lzp+fused-ctx-bwt"}
    # unified
    fused = _fused_encode_py(data, sa, rank)
    if fused is None:
        best = bytes([4]) + _v10._ctx_encode_py(data, sa, rank)
        best_info = {"path": "ctx-bwt"}
    else:
        best = bytes([0]) + fused
        best_info = {"path": "fused-ctx-bwt"}
        if len(data) < 65536:
            cand = bytes([4]) + _v10._ctx_encode_py(data, sa, rank)
            if len(cand) < len(best):
                best, best_info = cand, {"path": "ctx-bwt"}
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
            fused_t = _fused_encode_py(transformed, tsa, trank)
            if fused_t is None:
                cand = (bytes([2]) + struct.pack(
                    "<I", len(transformed) | 0x80000000)
                    + _v10._ctx_encode_py(transformed, tsa, trank))
                info = {"path": "lzp+ctx-bwt"}
            else:
                cand = (bytes([2]) + struct.pack("<I", len(transformed))
                        + fused_t)
                info = {"path": "lzp+fused-ctx-bwt"}
            if len(cand) < len(best):
                best, best_info = cand, info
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
        raise ValidationError("neural-arith v11: empty segment")
    path = payload[0]
    if path == 0:
        return _fused_decode_py(payload[1:], out_len)
    if path == 4:
        return _v10._ctx_decode_py(payload[1:], out_len)
    if path == 1:
        return _v7._lz_decode_py(payload[1:], out_len)
    if path == 2:
        if len(payload) < 5:
            raise ValidationError("neural-arith v11: truncated lzp segment")
        tlen_raw = struct.unpack_from("<I", payload, 1)[0]
        tlen = tlen_raw & 0x7FFFFFFF
        if tlen > 2 * out_len + 64:
            raise ValidationError("neural-arith v11: lzp length out of range")
        if tlen_raw & 0x80000000:
            transformed = _v10._ctx_decode_py(payload[5:], tlen)
        else:
            transformed = _fused_decode_py(payload[5:], tlen)
        return _v8.lzp_decode(transformed, out_len)
    if path == 3:
        return _v9._decode_block_py(payload, out_len, dictionary,
                                    dictionary_version)
    raise ValidationError("neural-arith v11: bad segment path")


# ---------------- native accelerator ----------------
_NATIVE_V11_CACHE = {"lib": None, "checked": False}


def _native_v11():
    if _NATIVE_V11_CACHE["checked"]:
        return _NATIVE_V11_CACHE["lib"]
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v11"):
        _NATIVE_V11_CACHE.update(lib=None, checked=True)
        return None
    lib.mxna_encode_block_v11.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p]
    lib.mxna_encode_block_v11.restype = ctypes.c_int
    lib.mxna_decode_block_v11.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.mxna_decode_block_v11.restype = ctypes.c_int
    _NATIVE_V11_CACHE.update(lib=lib, checked=True)
    return lib


def native_status() -> dict:
    lib = _native_v11()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


def _encode_block_native(lib, data, mode, dictionary=None,
                         dictionary_version=0):
    cap = len(data) + len(data) // 2 + 262144
    out = ctypes.create_string_buffer(cap)
    n = lib.mxna_encode_block_v11(
        data, len(data), out, cap, _MODE_NUM[mode],
        dictionary or b"", len(dictionary or b""),
        int(dictionary_version),
        bytes.fromhex(_v9.dictionary_id(dictionary))
        if dictionary else b"\x00" * 8)
    if n < 0 or (n == 0 and len(data) > 0):
        raise ValidationError(f"neural-arith v11 native encode failed ({n})")
    return out.raw[:n], {}


def _decode_block_native(lib, payload, out_len, dictionary=None,
                         dictionary_version=None):
    if payload[:1] == b"\x03":
        if len(payload) < 17 or dictionary is None or \
                payload[1:9].hex() != _v9.dictionary_id(dictionary):
            raise ValidationError(
                "neural-arith v11: segment requires immune dictionary; "
                "missing or mismatched dictionary (refused, never "
                "silently wrong)")
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block_v11(
        payload, len(payload), out, out_len,
        dictionary or b"", len(dictionary or b""),
        -1 if dictionary_version is None else int(dictionary_version))
    if r == -4:
        raise ValidationError(
            "neural-arith v11: segment requires immune dictionary; "
            "missing or mismatched dictionary (refused, never "
            "silently wrong)")
    if r != 0:
        raise ValidationError(
            f"neural-arith v11 native decode failed ({r}; corrupt)")
    return out.raw[:out_len]


_PATH_NAMES = {0: "fused-ctx-bwt", 1: "lz", 2: "lzp+fused-ctx-bwt",
               3: "dict-lz", 4: "ctx-bwt"}


def encode_v11(data, mode="unified", parallel=False, workers=4,
               force_reference=False, dictionary=None,
               dictionary_version=0, genes=None, inherit=True,
               cluster_iters=None, select=True):
    if mode not in MODES:
        raise ValidationError(f"neural-arith v11 mode must be one of {MODES}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v11 input cap {MAX_INPUT_BYTES} exceeded")
    if dictionary is not None and len(dictionary) > _v9.MAX_DICTIONARY_BYTES:
        raise ValidationError(
            f"neural-arith v11 dictionary cap "
            f"{_v9.MAX_DICTIONARY_BYTES} exceeded")
    if mode == "dict" and not dictionary:
        raise ValidationError("neural-arith v11 dict mode requires dictionary")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v11()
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
    out += struct.pack(">B", 11)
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


def decode_v11(stream, params=None, force_reference=False,
               dictionary=None, dictionary_version=None):
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError(
            "neural-arith v11: bad magic (corrupt or wrong codec)")
    if stream[4] != 11:
        raise ValidationError(
            f"neural-arith v11: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v11: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or \
            n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v11: corrupt block framing")
    if dictionary is None and params and params.get("_dictionary_bytes"):
        dictionary = params["_dictionary_bytes"]
    if dictionary_version is None and params and \
            params.get("dictionary_version") is not None and dictionary:
        dictionary_version = params["dictionary_version"]
    pos = 53
    lib = None if force_reference else _native_v11()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v11: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v11: corrupt block lengths")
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
        raise ValidationError("neural-arith v11: length mismatch (corrupt)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith v11: SHA-256 mismatch (corrupt; refused)")
    return bytes(out)
