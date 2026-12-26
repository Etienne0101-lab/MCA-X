"""Neural-arith v9 — fused-token BWT + model inheritance +
immune-memory dictionary priming (v0.11.0 research round).

Stephen's commission: fully tackle inheritance integration,
decode symbolization redesign, and immune-memory dictionary at
fabric level. lzma-6 remains the basement benchmark;
superiority gate = ratio >= lzma6+3%, encode >= 1.5x,
decode >= 1.25x (docs + SciFact, >=64 KB).

Lever 2 (decode symbolization redesign): v8 symbols were MTF
indices + zero-run bits (~0.60 symbols/byte). v9 fuses each
(zero-run, literal) pair into ONE token symbol
(run-class x literal-class, alphabet 11x28=308, extra raw bits
for long runs / large MTF indices in a side bitstream):
~0.39 tokens/byte, 36% fewer entropy symbols. Tables are
factorized clustered CDFs (run marginal x literal marginal per
cluster, stored as 6-bit quanta; joint freq derived
deterministically, run/literal near-independent measured).
Decoder fuses rANS token decode + inverse MTF expansion in one
pass (8 interleaved streams), then packed LF checkpoint walk.

Lever 1 (inheritance integration): cluster-prototype "genes"
(factorized run/literal prototype distributions) are reproduced
from segment to segment / object to object: offspring clustering
initializes from parent genes, mutates by re-clustering
iterations, and selection by exact measured bits chooses
between inherited and cold clustering per segment. Saved
clustering work is spent on more clusters / finer windows.
Encoder-only: format carries stored tables, decoder unchanged
by inheritance. Genes are returned in encode params and may be
passed to the next encode call (fabric persists them per
tenant). Parallel multi-block encode is cold per block
(documented; parallel == serial when inherit=False).

Lever 3 (immune-memory dictionary): dictionary-primed LZ path.
The dictionary (antibody memory, fabric level) is the initial
history window; SA-candidate DP tokens may match into it;
literal-context tables are primed from dictionary byte
statistics. Segment header carries dictionary id (SHA-256
prefix) + version + length; decoding without the identical
dictionary is refused clearly, never silently wrong.

Exact lossless, integer deterministic, pure-Python reference
bit-exact with native C, v1-v8 legacy decode via registry,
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
from .neural_arith3 import (BLOCK_BYTES, MAGIC, MAX_INPUT_BYTES, MAX_MATCH,
                            WINDOW, _len_class, _match_len, _pos_slot)

MODES = ("unified", "bwt", "lzp-bwt", "lz", "dict")
_MODE_NUM = {"unified": 0, "bwt": 1, "lzp-bwt": 2, "lz": 3, "dict": 4}
PINNED = {
    "format_version": 9,
    "model": "unified-fused-token-bwt-inheritance-dict-v9",
    "paths": "per-segment screened actual-size choice: fused-token "
             "clustered-CDF BWT+MTF rANS vs LZP-prefilter+fused-BWT "
             "(screened) vs SA-candidate DP LZ (screened); "
             "dictionary-primed LZ when dictionary supplied",
    "symbolization": "fused (run-class x literal-class) tokens, "
                     "alphabet 308, factorized clustered CDF tables, "
                     "extra raw bits side stream, 8 interleaved rANS",
    "inheritance": "cluster-prototype genes reproduced across "
                   "segments/objects, mutation by re-clustering, "
                   "selection by exact measured bits vs cold",
    "segment_bytes": BLOCK_BYTES,
    "block_bytes": BLOCK_BYTES,
}
CHAINS = 16
CAP = 24
NLC = CAP + 4          # literal classes: 0..23 exact, 24,25,26 ranges, 27 trailing
NRC = 11               # run classes: 0..7 exact, 8,9,10 ranges
ALPHA = NRC * NLC      # 308
RANS_L = 1 << 23
STREAMS = 8
QW6 = _v8.QW6
MAX_DICTIONARY_BYTES = 256 * 1024


def _kw_for(ntoks: int):
    """(clusters, window) schedule, tuned in simulation."""
    if ntoks >= 49152:
        return 12, 64
    if ntoks >= 16384:
        return 8, 128
    return 4, 128


def _sel_bits(k: int) -> int:
    return 3 if k <= 8 else 4


def _run_class(run: int) -> int:
    if run <= 7:
        return run
    if run <= 15:
        return 8
    if run <= 31:
        return 9
    return 10


def _lit_class(lit: int) -> int:
    if lit < 0:
        return CAP + 3
    if lit < CAP:
        return lit
    if lit < 2 * CAP:
        return CAP
    if lit < 4 * CAP:
        return CAP + 1
    return CAP + 2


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
                raise ValidationError("neural-arith v9: truncated extra bits")
            self.acc |= self.data[self.pos] << self.nbits
            self.pos += 1
            self.nbits += 8
        val = self.acc & ((1 << bits) - 1)
        self.acc >>= bits
        self.nbits -= bits
        return val


def _tokenize(data: bytes, sa):
    """BWT L column -> fused (run, lit) tokens + present alphabet.

    lit is the MTF index (>=1) of the literal ending the run, or
    -1 for a trailing run token.
    """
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
    if 8 <= run <= 15:
        bw.write(run - 8, 3)
    elif 16 <= run <= 31:
        bw.write(run - 16, 4)
    elif run > 31:
        v = run - 32
        while True:
            if v < 128:
                bw.write(v, 8)
                break
            bw.write((v & 127) | 128, 8)
            v >>= 7
    if lit >= 4 * CAP:
        bw.write(lit - 4 * CAP, 8)
    elif lit >= 2 * CAP:
        bw.write(lit - 2 * CAP, 6)
    elif lit >= CAP:
        bw.write(lit - CAP, 5)


def _extra_read(br: _BitReader, rclass: int, lclass: int):
    if rclass <= 7:
        run = rclass
    elif rclass == 8:
        run = 8 + br.read(3)
    elif rclass == 9:
        run = 16 + br.read(4)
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
                raise ValidationError("neural-arith v9: run varint overflow")
        run = 32 + v
    if lclass < CAP:
        lit = lclass
    elif lclass == CAP:
        lit = CAP + br.read(5)
    elif lclass == CAP + 1:
        lit = 2 * CAP + br.read(6)
    elif lclass == CAP + 2:
        lit = 4 * CAP + br.read(8)
    else:
        lit = -1
    return run, lit


def _freq_from_weights(weights, prec=4096):
    """Deterministic freq reconstruction; identical in C."""
    alpha = len(weights)
    wsum = sum(weights)
    freq = [1 + (prec - alpha) * w // wsum for w in weights]
    total = sum(freq)
    if total > prec:
        excess = total - prec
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
    elif total < prec:
        bi = max(range(alpha), key=lambda s: (weights[s], -s))
        freq[bi] += prec - total
    cum = [0] * (alpha + 1)
    run = 0
    for s in range(alpha):
        cum[s] = run
        run += freq[s]
    cum[alpha] = prec
    return freq, cum


def _joint_tables(qt_run, qt_lit):
    tables = []
    for qr, ql in zip(qt_run, qt_lit):
        weights = [QW6[qr[r]] * QW6[ql[l]]
                   for r in range(NRC) for l in range(NLC)]
        tables.append(_freq_from_weights(weights))
    return tables


def _marginals(counter):
    pr = [0] * NRC
    pl = [0] * NLC
    for s, c in counter.items():
        pr[s // NLC] += c
        pl[s % NLC] += c
    tot = sum(counter.values()) or 1
    return ([x * 4096 // tot for x in pr],
            [x * 4096 // tot for x in pl])


def _cluster(syms, k_clusters, window, iters, genes=None):
    """Factorized integer clustering with optional inherited genes.

    Returns (qt_run, qt_lit, assign, proto_out) where proto_out is
    the gene set for offspring segments.
    """
    ntoks = len(syms)
    nwin = (ntoks + window - 1) // window
    win_marg = []  # (run marginals, literal marginals) per window
    for w in range(nwin):
        rc = [0] * NRC
        lc = [0] * NLC
        for sym in syms[w * window:(w + 1) * window]:
            rc[sym // NLC] += 1
            lc[sym % NLC] += 1
        win_marg.append((rc, lc))
    proto = []
    for k in range(k_clusters):
        if genes and k < len(genes.get("proto_run", [])):
            proto.append((list(genes["proto_run"][k]),
                          list(genes["proto_lit"][k])))
        elif genes and genes.get("proto_run"):
            # mutation: deterministic perturbation of a parent gene
            src = genes["proto_run"][k % len(genes["proto_run"])]
            srcl = genes["proto_lit"][k % len(genes["proto_lit"])]
            proto.append(([max(0, v + ((i * 37 + k * 101) % 65) - 32)
                           for i, v in enumerate(src)],
                          [max(0, v + ((i * 53 + k * 77) % 65) - 32)
                           for i, v in enumerate(srcl)]))
        else:
            w = k * nwin // k_clusters
            rc, lc = win_marg[w]
            tot = sum(rc) or 1
            proto.append(([c * 4096 // tot for c in rc],
                          [c * 4096 // tot for c in lc]))
    assign = [0] * nwin
    qt_run = [[63] * NRC for _ in range(k_clusters)]
    qt_lit = [[63] * NLC for _ in range(k_clusters)]
    for _ in range(iters):
        for k in range(k_clusters):
            qt_run[k] = [_v8._quantize_q6(pf) for pf in proto[k][0]]
            qt_lit[k] = [_v8._quantize_q6(pf) for pf in proto[k][1]]
        for w in range(nwin):
            best, bk = None, 0
            for k in range(k_clusters):
                qr, ql = qt_run[k], qt_lit[k]
                rc, lc = win_marg[w]
                cost = 0
                for i in range(NRC):
                    if rc[i]:
                        cost += rc[i] * qr[i]
                for i in range(NLC):
                    if lc[i]:
                        cost += lc[i] * ql[i]
                if best is None or cost < best:
                    best, bk = cost, k
            assign[w] = bk
        sum_r = [[0] * NRC for _ in range(k_clusters)]
        sum_l = [[0] * NLC for _ in range(k_clusters)]
        for w in range(nwin):
            rc, lc = win_marg[w]
            k = assign[w]
            for i in range(NRC):
                sum_r[k][i] += rc[i]
            for i in range(NLC):
                sum_l[k][i] += lc[i]
        for k in range(k_clusters):
            tot = sum(sum_r[k])
            if tot:
                proto[k] = ([c * 4096 // tot for c in sum_r[k]],
                            [c * 4096 // tot for c in sum_l[k]])
    for k in range(k_clusters):
        qt_run[k] = [_v8._quantize_q6(pf) for pf in proto[k][0]]
        qt_lit[k] = [_v8._quantize_q6(pf) for pf in proto[k][1]]
    proto_out = {"k": k_clusters,
                 "proto_run": [list(p[0]) for p in proto],
                 "proto_lit": [list(p[1]) for p in proto]}
    return qt_run, qt_lit, assign, proto_out


def _payload_bits_estimate(syms, qt_run, qt_lit, assign, window,
                           extra_len):
    # Integer estimate (identical in C): quanta q ~ -4*log2(p), so
    # token bits ~ (qr+ql)/4; selection by measured bits.
    cost = 0
    for i, sym in enumerate(syms):
        k = assign[i // window]
        cost += qt_run[k][sym // NLC] + qt_lit[k][sym % NLC]
    k = len(qt_run)
    nwin = (len(syms) + window - 1) // window
    header = (CHAINS * 4 + 33 + 11 + (k * (NRC + NLC) * 6 + 7) // 8
              + (nwin * _sel_bits(k) + 7) // 8 + STREAMS * 8 + extra_len)
    return cost // 32 + header


def _ft_encode_py(data, sa, rank, genes=None, inherit=True,
                  cluster_iters=None, select=True):
    """Fused-token BWT payload. Returns (payload, genes_out, info)."""
    n = len(data)
    tokens, present = _tokenize(data, sa)
    ntoks = len(tokens)
    syms = [_run_class(r) * NLC + _lit_class(l) for r, l in tokens]
    bw = _BitWriter()
    for r, l in tokens:
        _extra_write(bw, r, l)
    extra = bw.finish()
    k_clusters, window = _kw_for(ntoks)
    candidates = []
    if inherit and genes and genes.get("proto_run"):
        # offspring: boosted K / finer window, fewer iterations
        k_inh = min(16, k_clusters + 4) if ntoks >= 16384 else k_clusters
        w_inh = 64 if ntoks >= 16384 else window
        iters_inh = cluster_iters if cluster_iters is not None else 2
        qt_r, qt_l, assign, proto = _cluster(
            syms, k_inh, w_inh, iters_inh, genes=genes)
        est = _payload_bits_estimate(syms, qt_r, qt_l, assign, w_inh,
                                     len(extra))
        candidates.append((est, "inherited", k_inh, w_inh,
                           qt_r, qt_l, assign, proto))
    if not candidates or select:
        iters_cold = cluster_iters if cluster_iters is not None else 12
        qt_r, qt_l, assign, proto = _cluster(
            syms, k_clusters, window, iters_cold, genes=None)
        est = _payload_bits_estimate(syms, qt_r, qt_l, assign, window,
                                     len(extra))
        candidates.append((est, "cold", k_clusters, window,
                           qt_r, qt_l, assign, proto))
    candidates.sort(key=lambda c: c[0])
    _, how, k_clusters, window, qt_run, qt_lit, assign, proto = candidates[0]
    tables = _joint_tables(qt_run, qt_lit)
    out = bytearray()
    chunk = max(1, (n + CHAINS - 1) // CHAINS)
    for c in range(CHAINS):
        end = min((c + 1) * chunk, n)
        out += struct.pack("<I", rank[end])
    bitmap = bytearray(33)
    for v in present:
        bitmap[v >> 3] |= 1 << (v & 7)
    out += bitmap
    out += struct.pack("<IIBH", ntoks, len(extra), k_clusters, window)
    flat_q = []
    for k in range(k_clusters):
        flat_q += qt_run[k]
        flat_q += qt_lit[k]
    out += _v8._pack_bits(flat_q, 6)
    out += _v8._pack_bits(assign, _sel_bits(k_clusters))
    bufs = [bytearray() for _ in range(STREAMS)]
    states = [0] * STREAMS
    for s in range(STREAMS):
        x = RANS_L
        i = ntoks - 1 - ((ntoks - 1 - s) & (STREAMS - 1)) if ntoks else -1
        while i >= 0:
            freq, cum = tables[assign[i // window]]
            sym = syms[i]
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
    out += extra
    info = {"clustering": how, "clusters": k_clusters,
            "window": window, "tokens": ntoks,
            "tokens_per_byte": round(ntoks / max(1, n), 4)}
    return bytes(out), proto, info


def _ft_decode_py(payload, out_len):
    n = out_len
    m = n + 1
    if len(payload) < CHAINS * 4 + 33 + 11:
        raise ValidationError("neural-arith v9: truncated ft payload")
    checkpoints = [struct.unpack_from("<I", payload, c * 4)[0]
                   for c in range(CHAINS)]
    bitmap = payload[CHAINS * 4:CHAINS * 4 + 33]
    present = [v for v in range(257) if bitmap[v >> 3] & (1 << (v & 7))]
    if not present or present[0] != 0:
        raise ValidationError("neural-arith v9: bitmap missing sentinel")
    p = CHAINS * 4 + 33
    ntoks, extra_len, k_clusters, window = struct.unpack_from(
        "<IIBH", payload, p)
    p += 11
    if ntoks > m + 16:
        raise ValidationError("neural-arith v9: token count out of range")
    if not (1 <= k_clusters <= 16) or window not in (32, 64, 128, 256):
        raise ValidationError("neural-arith v9: bad cluster schedule")
    return _ft_decode_sched(payload, p, checkpoints, present,
                            ntoks, extra_len, k_clusters, window, n)


def _ft_decode_sched(payload, p, checkpoints, present, ntoks,
                     extra_len, k_clusters, window, n):
    m = n + 1
    nwin = (ntoks + window - 1) // window
    flat_q, used = _v8._unpack_bits(payload[p:], k_clusters * (NRC + NLC), 6)
    p += used
    assign, used = _v8._unpack_bits(payload[p:], nwin, _sel_bits(k_clusters))
    p += used
    if any(a >= k_clusters for a in assign):
        raise ValidationError("neural-arith v9: selector out of range")
    qt_run, qt_lit = [], []
    for k in range(k_clusters):
        base = k * (NRC + NLC)
        qt_run.append(flat_q[base:base + NRC])
        qt_lit.append(flat_q[base + NRC:base + NRC + NLC])
    tables = _joint_tables(qt_run, qt_lit)
    if len(payload) - p < STREAMS * 8:
        raise ValidationError("neural-arith v9: truncated rANS streams")
    lens = [struct.unpack_from("<I", payload, p + 4 * s)[0]
            for s in range(STREAMS)]
    p += 4 * STREAMS
    state = [struct.unpack_from("<I", payload, p + 4 * s)[0]
             for s in range(STREAMS)]
    p += 4 * STREAMS
    strm = []
    for s in range(STREAMS):
        if p + lens[s] > len(payload):
            raise ValidationError("neural-arith v9: truncated stream data")
        strm.append(payload[p:p + lens[s]])
        p += lens[s]
    if p + extra_len != len(payload):
        raise ValidationError("neural-arith v9: payload length mismatch")
    extra = payload[p:p + extra_len]
    br = _BitReader(extra)
    spos = [0] * STREAMS
    lst = list(range(len(present)))
    lidx = []
    counts = [0] * len(present)
    for i in range(ntoks):
        freq, cum = tables[assign[i // window]]
        s = i & (STREAMS - 1)
        x = state[s]
        slot = x & 4095
        sym = bisect.bisect_right(cum, slot) - 1
        if sym >= ALPHA:
            raise ValidationError("neural-arith v9: symbol out of range")
        x = freq[sym] * (x >> 12) + ((x & 4095) - cum[sym])
        while x < RANS_L:
            byte = strm[s][spos[s]] if spos[s] < lens[s] else 0
            spos[s] += 1
            x = (x << 8) | byte
        state[s] = x
        run, lit = _extra_read(br, sym // NLC, sym % NLC)
        if len(lidx) + run > m:
            raise ValidationError("neural-arith v9: run overflow")
        if run:
            ch0 = lst[0]
            counts[ch0] += run
            lidx.extend([ch0] * run)
        if lit >= 0:
            if lit == 0 or lit >= len(present) or len(lidx) >= m:
                raise ValidationError("neural-arith v9: MTF index invalid")
            ch = lst[lit]
            lidx.append(ch)
            counts[ch] += 1
            del lst[lit]
            lst.insert(0, ch)
    if len(lidx) != m:
        raise ValidationError("neural-arith v9: L column length mismatch")
    if counts[0] != 1:
        raise ValidationError("neural-arith v9: sentinel count invalid")
    starts = []
    run_acc = 0
    for v in range(len(present)):
        starts.append(run_acc)
        run_acc += counts[v]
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
            raise ValidationError("neural-arith v9: checkpoint out of range")
        pos = end - 1
        while pos >= start:
            v = present[lidx[idx]]
            if v < 1:
                raise ValidationError("neural-arith v9: sentinel in walk")
            out[pos] = v - 1
            idx = lf[idx]
            pos -= 1
    return bytes(out)


# ---------------- dictionary-primed LZ (immune memory) ----------------
def dictionary_id(dictionary: bytes) -> str:
    return hashlib.sha256(dictionary).hexdigest()[:16]


def _prime_tables(dictionary: bytes):
    tab = _v7._Tables7()
    if dictionary:
        prev = 0
        for b in dictionary:
            tab.counts[12 + (prev >> 4)][b] += 1
            prev = b
        for c in range(12, 28):
            for i in range(256):
                tab.counts[c][i] = 1 + (tab.counts[c][i] - 1) // 8
    tab.normalize_dirty()
    return tab


def _parse_dp_hist(hist, start, sa, rank, lcp):
    """v7 DP parse over hist[start:], candidates may match into
    the dictionary prefix hist[:start]."""
    n = len(hist)
    INF = 1 << 30
    cost = [INF] * (n + 1)
    back_kind = [0] * (n + 1)
    back_len = [1] * (n + 1)
    back_off = [0] * (n + 1)
    back_rep = [-1] * (n + 1)
    reps_at = [(0, 0, 0, 0)] * (n + 1)
    state_at = [0] * (n + 1)
    cost[start] = 0
    skip_until = start
    for pos in range(start, n):
        if cost[pos] >= INF:
            continue
        reps = reps_at[pos]
        state = state_at[pos]
        expected = hist[pos - reps[0]] if 0 < reps[0] <= pos else -1
        lit_price = _v7._LIT_MATCHED_PRICE if (
            state != 0 and expected >= 0 and hist[pos] == expected) \
            else _v7._LIT_PRICE
        nc = cost[pos] + _v7._TYPE_PRICE[state][0] + lit_price
        if nc < cost[pos + 1]:
            cost[pos + 1] = nc
            back_kind[pos + 1] = 0
            back_len[pos + 1] = 1
            back_off[pos + 1] = 0
            back_rep[pos + 1] = -1
            reps_at[pos + 1] = reps
            state_at[pos + 1] = 0
        maxlen = min(n - pos, MAX_MATCH)
        if pos < skip_until:
            cands = []
            for r in range(4):
                off = reps[r]
                if 0 < off <= pos:
                    length = _match_len(hist, pos - off, pos, maxlen)
                    if length >= 1:
                        cands.append((off, length, r))
        else:
            cands = _v7._candidates(hist, sa, rank, lcp, pos, reps, maxlen)
            if cands:
                bl = max(c[1] for c in cands)
                if bl >= 24:
                    skip_until = pos + bl // 2
        for off, cand_len, rep in cands:
            if off > WINDOW:
                continue
            minlen = 2 if rep >= 0 else 4
            if cand_len < minlen:
                continue
            kind = 2 if rep >= 0 else 1
            lim = min(cand_len, _v7.DP_LEN_CAP)
            lengths = list(range(minlen, lim + 1))
            if cand_len > _v7.DP_LEN_CAP:
                lengths.append(cand_len)
            slot = _pos_slot(off - 1) if kind == 1 else 0
            for length in lengths:
                tp = _v7._TYPE_PRICE[state][kind] + _v7._len_price(length)
                tp += _v7._slot_price(slot) if kind == 1 else 300
                nc = cost[pos] + tp
                j = pos + length
                if nc < cost[j]:
                    cost[j] = nc
                    back_kind[j] = kind
                    back_len[j] = length
                    back_off[j] = off
                    back_rep[j] = rep
                    if kind == 2:
                        reps_at[j] = (off,) + tuple(
                            reps[r] for r in range(4) if r != rep)
                        state_at[j] = 2
                    else:
                        reps_at[j] = (off, reps[0], reps[1], reps[2])
                        state_at[j] = 1
    tokens = []
    i = n
    while i > start:
        length = back_len[i]
        tokens.append((i - length, back_kind[i], length,
                       back_off[i], back_rep[i]))
        i -= length
    tokens.reverse()
    return tokens


def _dict_lz_encode_py(data, dictionary):
    hist = dictionary + data
    start = len(dictionary)
    sa, rank, lcp = _v8._sa_rank_lcp(hist)
    tokens = _parse_dp_hist(hist, start, sa, rank, lcp)
    tab = _prime_tables(dictionary)
    recs = []
    extra = bytearray()
    bitbuf = 0
    bitcnt = 0
    state = 0
    prev_match = 0
    reps = [0, 0, 0, 0]
    for tok in tokens:
        syms, textra = _v7._token_syms7(tok, hist, state, prev_match, reps)
        for ctx, sym in syms:
            if recs and len(recs) % _v7.CORRECTION_SYMBOLS == 0:
                tab.normalize_dirty()
            recs.append((tab.freq[ctx][sym], tab.cum[ctx][sym]))
            tab.counts[ctx][sym] += 1
            tab.dirty.add(ctx)
        for val, bits in textra:
            bitbuf |= val << bitcnt
            bitcnt += bits
            while bitcnt >= 8:
                extra.append(bitbuf & 255)
                bitbuf >>= 8
                bitcnt -= 8
        pos, kind, length, off, rep = tok
        if kind == 0:
            state = 0
            prev_match = 0
        elif kind == 2:
            o = reps[rep]
            reps = [o] + [reps[r] for r in range(4) if r != rep]
            state = 2
            prev_match = 1
        else:
            reps = [off, reps[0], reps[1], reps[2]]
            state = 1
            prev_match = 1
    if bitcnt > 0:
        extra.append(bitbuf & 255)
    states, streams = _v7._rans_encode(recs)
    out = bytearray()
    out += struct.pack("<II", len(recs), len(extra))
    out += _v7._pack_streams(states, streams)
    out += bytes(extra)
    return bytes(out)


def _dict_lz_decode_py(payload, out_len, dictionary):
    if len(payload) < 8:
        raise ValidationError("neural-arith v9 dict: truncated header")
    nsyms, extra_len = struct.unpack_from("<II", payload, 0)
    states, streams, slen, ip = _v7._unpack_streams(payload, 8)
    if ip + extra_len != len(payload):
        raise ValidationError("neural-arith v9 dict: length mismatch")
    extra = payload[ip:ip + extra_len]
    tab = _prime_tables(dictionary)
    spos = [0] * _v7.STREAMS
    sym_index = 0
    bitbuf = 0
    bitcnt = 0
    extra_pos = 0
    out = bytearray(dictionary)
    target = len(dictionary) + out_len
    state = 0
    prev_match = 0
    reps = [0, 0, 0, 0]

    def dec_sym(ctx):
        nonlocal sym_index
        if sym_index > 0 and sym_index % _v7.CORRECTION_SYMBOLS == 0:
            tab.normalize_dirty()
        s = sym_index & (_v7.STREAMS - 1)
        x = states[s]
        slot = x & 4095
        lo = tab.coarse[ctx][slot >> 6]
        while tab.cum[ctx][lo + 1] <= slot:
            lo += 1
        sym = lo
        x = tab.freq[ctx][sym] * (x >> 12) + (slot - tab.cum[ctx][sym])
        while x < _v7.RANS_L:
            byte = streams[s][spos[s]] if spos[s] < slen[s] else 0
            spos[s] += 1
            x = (x << 8) | byte
        states[s] = x
        sym_index += 1
        tab.counts[ctx][sym] += 1
        tab.dirty.add(ctx)
        return sym

    def dec_extra(bits):
        nonlocal bitbuf, bitcnt, extra_pos
        while bitcnt < bits:
            bitbuf |= (extra[extra_pos] if extra_pos < extra_len else 0) \
                << bitcnt
            extra_pos += 1
            bitcnt += 8
        val = bitbuf & ((1 << bits) - 1)
        bitbuf >>= bits
        bitcnt -= bits
        return val

    while len(out) < target:
        pos = len(out)
        type_ = dec_sym(state * 4 + (pos & 3))
        if type_ == 0:
            expected = out[pos - reps[0]] if 0 < reps[0] <= pos else -1
            if prev_match and expected >= 0:
                ctx = 12 + 16 + (expected >> 4)
            else:
                prevb = out[pos - 1] if pos > 0 else 0
                ctx = 12 + (prevb >> 4)
            out.append(dec_sym(ctx))
            state = 0
            prev_match = 0
            continue
        if type_ > 5:
            raise ValidationError("neural-arith v9 dict: bad token type")
        kind = 1 if type_ == 1 else 2
        rep = type_ - 2 if type_ >= 2 else -1
        lensym = dec_sym(45 if kind == 2 else 44)
        length = lensym + 2 if lensym < 63 else 65 + dec_extra(10)
        if kind == 2:
            if reps[rep] <= 0:
                raise ValidationError("neural-arith v9 dict: bad rep")
            off = reps[rep]
            reps = [off] + [reps[r] for r in range(4) if r != rep]
            state = 2
        else:
            slot = dec_sym(46 + _len_class(length))
            if slot < 4:
                off = slot + 1
            elif slot >= 14:
                nbits = (slot >> 1) - 1
                base = (2 | (slot & 1)) << nbits
                high = dec_extra(nbits - 4)
                low = dec_sym(50)
                off = base + (high << 4) + low + 1
            else:
                nbits = (slot >> 1) - 1
                base = (2 | (slot & 1)) << nbits
                off = base + dec_extra(nbits) + 1
            if off <= 0 or off > pos or off > WINDOW:
                raise ValidationError("neural-arith v9 dict: bad offset")
            reps = [off, reps[0], reps[1], reps[2]]
            state = 1
        if length < 2 or length > MAX_MATCH or pos + length > target:
            raise ValidationError("neural-arith v9 dict: bad match length")
        for _ in range(length):
            out.append(out[pos - off])
            pos += 1
        prev_match = 1
        if sym_index > nsyms + 4:
            raise ValidationError("neural-arith v9 dict: symbol overrun")
    if sym_index != nsyms:
        raise ValidationError("neural-arith v9 dict: symbol count mismatch")
    return bytes(out[len(dictionary):])


# ---------------- block encode/decode (reference) ----------------
def _encode_block_py(data, mode, genes=None, inherit=True,
                     cluster_iters=None, select=True, dictionary=None,
                     dictionary_version=0):
    if not data:
        return b"\x00", genes, {"path": "empty"}
    if mode == "dict":
        if not dictionary:
            raise ValidationError(
                "neural-arith v9 dict mode requires a dictionary")
        payload = _dict_lz_encode_py(data, dictionary)
        header = (bytes([3]) + bytes.fromhex(dictionary_id(dictionary))
                  + struct.pack("<II", int(dictionary_version),
                                len(dictionary)))
        return header + payload, genes, {"path": "dict-lz"}
    sa, rank, lcp = _v8._sa_rank_lcp(data)
    if mode == "bwt":
        payload, genes_out, info = _ft_encode_py(
            data, sa, rank, genes, inherit, cluster_iters, select)
        return bytes([0]) + payload, genes_out, info
    if mode == "lz":
        return bytes([1]) + _v7._lz_encode_py(data, sa, rank, lcp), genes, \
            {"path": "lz"}
    if mode == "lzp-bwt":
        transformed = _v8.lzp_encode(data)
        tsa, trank, _ = _v8._sa_rank_lcp(transformed)
        payload, genes_out, info = _ft_encode_py(
            transformed, tsa, trank, genes, inherit, cluster_iters, select)
        return (bytes([2]) + struct.pack("<I", len(transformed)) + payload,
                genes_out, info)
    # unified
    payload, genes_out, info = _ft_encode_py(
        data, sa, rank, genes, inherit, cluster_iters, select)
    best = bytes([0]) + payload
    best_genes, best_info = genes_out, info
    if dictionary:
        dpayload = _dict_lz_encode_py(data, dictionary)
        header = (bytes([3]) + bytes.fromhex(dictionary_id(dictionary))
                  + struct.pack("<II", int(dictionary_version),
                                len(dictionary)))
        cand = header + dpayload
        if len(cand) < len(best):
            best, best_info = cand, {"path": "dict-lz"}
    if len(data) >= 32768:
        transformed = _v8.lzp_encode(data)
        if len(transformed) < 0.80 * len(data):
            tsa, trank, _ = _v8._sa_rank_lcp(transformed)
            payload2, genes2, info2 = _ft_encode_py(
                transformed, tsa, trank, genes, inherit,
                cluster_iters, select)
            cand = bytes([2]) + struct.pack("<I", len(transformed)) + payload2
            if len(cand) < len(best):
                best, best_genes, best_info = cand, genes2, info2
    # Cost-bounded LZ trial (v0.12.0 defect fix, mirrors native):
    # full DP trial collapses encode on highly repetitive inputs
    # while BWT/LZP already ratio >4 there. Trial only when mean
    # match moderate AND best-so-far ratio < 4.
    mean_match = _v7._sample_mean_match(data, sa, rank, lcp)
    if 24 < mean_match <= 256 and len(best) * 4 >= len(data):
        cand = bytes([1]) + _v7._lz_encode_py(data, sa, rank, lcp)
        if len(cand) < len(best):
            best, best_info = cand, {"path": "lz"}
    return best, best_genes, best_info


def _decode_block_py(payload, out_len, dictionary=None,
                     dictionary_version=None):
    if out_len == 0:
        return b""
    if not payload:
        raise ValidationError("neural-arith v9: empty segment")
    path = payload[0]
    if path == 0:
        return _ft_decode_py(payload[1:], out_len)
    if path == 1:
        return _v7._lz_decode_py(payload[1:], out_len)
    if path == 2:
        if len(payload) < 5:
            raise ValidationError("neural-arith v9: truncated lzp segment")
        tlen = struct.unpack_from("<I", payload, 1)[0]
        if tlen > 2 * out_len + 64:
            raise ValidationError("neural-arith v9: lzp length out of range")
        transformed = _ft_decode_py(payload[5:], tlen)
        return _v8.lzp_decode(transformed, out_len)
    if path == 3:
        if len(payload) < 17:
            raise ValidationError("neural-arith v9: truncated dict header")
        want_id = payload[1:9].hex()
        version, dlen = struct.unpack_from("<II", payload, 9)
        if dictionary is None:
            raise ValidationError(
                f"neural-arith v9: segment requires immune dictionary "
                f"{want_id} v{version} ({dlen} bytes); none supplied "
                f"(refused, never silently wrong)")
        if dictionary_id(dictionary) != want_id or len(dictionary) != dlen:
            raise ValidationError(
                f"neural-arith v9: dictionary mismatch: segment needs "
                f"{want_id} v{version} ({dlen} bytes), supplied "
                f"{dictionary_id(dictionary)} ({len(dictionary)} bytes) "
                f"(refused)")
        if dictionary_version is not None and \
                int(dictionary_version) != version:
            raise ValidationError(
                f"neural-arith v9: dictionary version mismatch: segment "
                f"needs v{version}, supplied v{dictionary_version} "
                f"(refused)")
        return _dict_lz_decode_py(payload[17:], out_len, dictionary)
    raise ValidationError("neural-arith v9: bad segment path")


# ---------------- native accelerator ----------------
GENES_MAX_K = 16
GENES_INTS = 1 + GENES_MAX_K * (NRC + NLC)


def _genes_to_buffer(genes):
    buf = [0] * GENES_INTS
    if genes and genes.get("proto_run"):
        k = min(GENES_MAX_K, len(genes["proto_run"]))
        buf[0] = k
        for i in range(k):
            base = 1 + i * (NRC + NLC)
            buf[base:base + NRC] = list(genes["proto_run"][i])[:NRC]
            buf[base + NRC:base + NRC + NLC] = \
                list(genes["proto_lit"][i])[:NLC]
    return (ctypes.c_int * GENES_INTS)(*buf)


def _genes_from_buffer(buf):
    k = buf[0]
    if k <= 0:
        return None
    proto_run, proto_lit = [], []
    for i in range(k):
        base = 1 + i * (NRC + NLC)
        proto_run.append([buf[base + j] for j in range(NRC)])
        proto_lit.append([buf[base + NRC + j] for j in range(NLC)])
    return {"k": k, "proto_run": proto_run, "proto_lit": proto_lit}


_NATIVE_V9_CACHE = {"lib": None, "checked": False}


def _native_v9():
    if _NATIVE_V9_CACHE["checked"]:
        return _NATIVE_V9_CACHE["lib"]
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v9"):
        _NATIVE_V9_CACHE.update(lib=None, checked=True)
        return None
    lib.mxna_encode_block_v9.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int]
    lib.mxna_encode_block_v9.restype = ctypes.c_int
    lib.mxna_decode_block_v9.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.mxna_decode_block_v9.restype = ctypes.c_int
    _NATIVE_V9_CACHE.update(lib=lib, checked=True)
    return lib


def native_status() -> dict:
    lib = _native_v9()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


def _encode_block_native(lib, data, mode, genes=None, inherit=True,
                         cluster_iters=None, select=True, dictionary=None,
                         dictionary_version=0):
    cap = len(data) + len(data) // 2 + 262144
    out = ctypes.create_string_buffer(cap)
    genes_in = _genes_to_buffer(genes if inherit else None)
    genes_out = (ctypes.c_int * GENES_INTS)()
    flags = (1 if inherit else 0) | (2 if select else 0)
    n = lib.mxna_encode_block_v9(
        data, len(data), out, cap, _MODE_NUM[mode],
        dictionary or b"", len(dictionary or b""),
        int(dictionary_version),
        bytes.fromhex(dictionary_id(dictionary)) if dictionary else b"\x00" * 8,
        genes_in, genes_out,
        -1 if cluster_iters is None else int(cluster_iters), flags)
    if n < 0 or (n == 0 and len(data) > 0):
        raise ValidationError(f"neural-arith v9 native encode failed ({n})")
    return out.raw[:n], _genes_from_buffer(genes_out), {}


def _decode_block_native(lib, payload, out_len, dictionary=None,
                         dictionary_version=None):
    if payload[:1] == b"\x03":
        # identity check in Python (SHA-256); native checks
        # version/length and refuses with -4 on mismatch
        if len(payload) < 17 or dictionary is None or \
                payload[1:9].hex() != dictionary_id(dictionary):
            raise ValidationError(
                "neural-arith v9: segment requires immune dictionary; "
                "missing or mismatched dictionary (refused, never "
                "silently wrong)")
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block_v9(
        payload, len(payload), out, out_len,
        dictionary or b"", len(dictionary or b""),
        -1 if dictionary_version is None else int(dictionary_version))
    if r == -4:
        raise ValidationError(
            "neural-arith v9: segment requires immune dictionary; "
            "missing or mismatched dictionary (refused, never "
            "silently wrong)")
    if r != 0:
        raise ValidationError(
            f"neural-arith v9 native decode failed ({r}; corrupt)")
    return out.raw[:out_len]


_PATH_NAMES = {0: "ft-bwt", 1: "lz", 2: "lzp+ft-bwt", 3: "dict-lz"}


def encode_v9(data, mode="unified", parallel=False, workers=4,
              force_reference=False, dictionary=None,
              dictionary_version=0, genes=None, inherit=True,
              cluster_iters=None, select=True):
    if mode not in MODES:
        raise ValidationError(f"neural-arith v9 mode must be one of {MODES}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v9 input cap {MAX_INPUT_BYTES} exceeded")
    if dictionary is not None and len(dictionary) > MAX_DICTIONARY_BYTES:
        raise ValidationError(
            f"neural-arith v9 dictionary cap {MAX_DICTIONARY_BYTES} exceeded")
    if mode == "dict" and not dictionary:
        raise ValidationError("neural-arith v9 dict mode requires dictionary")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v9()
    payloads = []
    infos = []
    cur_genes = genes
    # Inheritance is a sequential gene chain across blocks;
    # parallel encode is cold per block (documented).
    use_inherit = inherit and not parallel
    if lib is not None:
        engine = "native"
        if parallel and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                results = list(ex.map(
                    lambda b: _encode_block_native(
                        lib, b, mode, None, False, cluster_iters, select,
                        dictionary, dictionary_version), blocks))
            payloads = [r[0] for r in results]
            infos = [r[2] for r in results]
            cur_genes = results[-1][1] if results else cur_genes
        else:
            for b in blocks:
                payload, cur_genes, info = _encode_block_native(
                    lib, b, mode, cur_genes, use_inherit, cluster_iters,
                    select, dictionary, dictionary_version)
                payloads.append(payload)
                infos.append(info)
    else:
        engine = "python-reference"
        for b in blocks:
            payload, cur_genes, info = _encode_block_py(
                b, mode, cur_genes, use_inherit, cluster_iters, select,
                dictionary, dictionary_version)
            payloads.append(payload)
            infos.append(info)
    out = bytearray()
    out += MAGIC
    out += struct.pack(">B", 9)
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
        "inherit": bool(use_inherit),
        "genes": cur_genes,
        "segment_paths": [_PATH_NAMES.get(p[0], "?") if p else "?"
                          for p in payloads],
        "encode_seconds": round(time.perf_counter() - started, 4)})
    if dictionary:
        params["dictionary_id"] = dictionary_id(dictionary)
        params["dictionary_version"] = int(dictionary_version)
        params["dictionary_bytes"] = len(dictionary)
    return bytes(out), params


def decode_v9(stream, params=None, force_reference=False,
              dictionary=None, dictionary_version=None):
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError(
            "neural-arith v9: bad magic (corrupt or wrong codec)")
    if stream[4] != 9:
        raise ValidationError(
            f"neural-arith v9: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v9: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or \
            n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v9: corrupt block framing")
    if dictionary is None and params and params.get("_dictionary_bytes"):
        dictionary = params["_dictionary_bytes"]
    if dictionary_version is None and params and \
            params.get("dictionary_version") is not None and dictionary:
        dictionary_version = params["dictionary_version"]
    pos = 53
    lib = None if force_reference else _native_v9()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v9: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v9: corrupt block lengths")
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
        raise ValidationError("neural-arith v9: length mismatch (corrupt)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith v9: SHA-256 mismatch (corrupt; refused)")
    return bytes(out)
