"""Neural arithmetic coding v7 — unified hybrid (v0.9.0).

One unified mode, two entropy paths per 1 MiB segment, chosen by
ACTUAL encoded size (decoder told by the segment path byte):

- BWT path (ratio): SA-IS suffix array (native) / prefix-doubling
  (reference, identical SA) -> Burrows-Wheeler transform with
  sentinel -> present-alphabet MTF + zero-run coding -> adaptive
  CDF rANS (8 interleaved streams; per-symbol freq tracking with
  donor decay, Fenwick cum/find). Decode: symbol rANS + inverse
  MTF/RLE + inverse BWT as 8 interleaved LF chains from stored
  checkpoints (memory-level parallelism; checkpoints derived
  from suffix ranks at encode time, 32 bytes/segment).
- LZ path (encode/decode speed, non-text fallback): suffix-array
  neighbour candidates (SA + Kasai LCP, previous-occurrence
  expansion) feeding an accelerated optimal DP, token symbols
  (type/literal/length/offset-slot/aligned-low) under causal
  CDF snapshots with correction rebuilds, 8 interleaved rANS
  streams. The SA is built once and shared by both paths.

LZMA preset 6 is treated as the basement benchmark: the gate in
codecs.neural_archival_gate reports parity and superiority tiers
(ratio >= lzma6+3%, encode >= 1.5x, decode >= 1.25x) with exact
margins; ARCHIVAL promotion requires the superiority tier.
Measured verdict: docs/BENCHMARKS.md v0.9.0. Bit-exact pure-Python
reference; v1-v6 streams remain decodable via registry dispatch.
"""
from __future__ import annotations
import ctypes
import hashlib
import struct
import time
from concurrent.futures import ThreadPoolExecutor

from ..util import ValidationError
from . import neural_arith2 as _v2
from .neural_arith3 import (BLOCK_BYTES, MAGIC, MAX_INPUT_BYTES, MAX_MATCH,
                            WINDOW, _len_class, _match_len, _pos_slot)

STREAMS = 8
RANS_L = 1 << 23
CHAINS = 8
CORRECTION_SYMBOLS = 1024
DP_LEN_CAP = 64
MODES = ("unified", "bwt", "lz")
PINNED = {
    "format_version": 7,
    "model": "unified-bwt-lz-hybrid-v7",
    "paths": "per-segment screened actual-size choice: BWT+MTF/RLE "
             "snapshot-CDF rANS vs SA-candidate DP token-symbol rANS; "
             "sampled mean longest-match <= 24 skips LZ DP",
    "suffix_array": "SA-IS native / prefix-doubling reference (identical SA)",
    "entropy": "8 interleaved rANS streams, integer-only",
    "segment_bytes": BLOCK_BYTES,
    "block_bytes": BLOCK_BYTES,
}

# DP price model (1/256 bit), identical in C and Python.
_TYPE_PRICE = ((300, 900, 1100), (700, 500, 900), (500, 700, 600))
_LIT_PRICE = 1250
_LIT_MATCHED_PRICE = 700


def _len_price(length):
    if length <= 2:
        return 700
    if length == 3:
        return 800
    if length == 4:
        return 900
    if length == 5:
        return 1000
    if length == 6:
        return 1100
    if length == 7:
        return 1200
    if length == 8:
        return 1300
    if length == 9:
        return 1400
    if length <= 17:
        return 1600
    if length <= 33:
        return 1900
    if length <= 64:
        return 2200
    return 2500 + 10 * 256


def _slot_price(slot):
    price = 600 + slot * 80
    if slot >= 14:
        price += ((slot >> 1) - 5) * 256 + 700
    elif slot >= 4:
        price += ((slot >> 1) - 1) * 256
    return price


# ---------------- suffix array (reference) ----------------
def _build_sa(t):
    """Prefix-doubling radix SA for int alphabet list t (sentinel last,
    unique minimum). Identical output to native SA-IS."""
    n = len(t)
    sa = list(range(n))
    rank = list(t)
    tmp = [0] * n
    k = 1
    while True:
        maxr = max(rank) + 1

        def counting_sort(keyfn):
            cnt = [0] * (maxr + 1)
            for i in sa:
                cnt[keyfn(i)] += 1
            s = 0
            for i in range(maxr + 1):
                c = cnt[i]
                cnt[i] = s
                s += c
            out = [0] * n
            for i in sa:
                key = keyfn(i)
                out[cnt[key]] = i
                cnt[key] += 1
            return out

        sa = counting_sort(lambda i: rank[i + k] + 1 if i + k < n else 0)
        sa = counting_sort(lambda i: rank[i] + 1)
        tmp[sa[0]] = 0
        r = 0
        for i in range(1, n):
            a, b = sa[i - 1], sa[i]
            if rank[a] != rank[b] or \
                    (rank[a + k] if a + k < n else -1) != \
                    (rank[b + k] if b + k < n else -1):
                r += 1
            tmp[b] = r
        rank = list(tmp)
        if r == n - 1:
            return sa
        k <<= 1


def _rank_lcp(t, sa):
    n = len(t)
    rank = [0] * n
    for i, p in enumerate(sa):
        rank[p] = i
    lcp = [0] * n
    h = 0
    for i in range(n):
        r = rank[i]
        if r == 0:
            continue
        j = sa[r - 1]
        while i + h < n and j + h < n and t[i + h] == t[j + h]:
            h += 1
        lcp[r] = h
        if h:
            h -= 1
    return rank, lcp


# ---------------- snapshot CDF (BWT symbols) ----------------
SNAPSHOT_SYMBOLS = 512


class _SnapshotCDF:
    """Causal CDF snapshot: freq/cum rebuilt every 512 symbols from
    decayed counts (prior-seeded, 3/4 decay at rebuild). Encoder
    records (freq, cum); decoder recounts and rebuilds identically.
    Measured vs per-symbol adaptive tracking and frozen snapshots
    in docs/NEURAL_CODEC_RESEARCH.md v0.9.0."""

    def __init__(self, alpha):
        self.alpha = alpha
        self.counts = [max(1, 500 // (s + 2)) for s in range(alpha)]
        self.freq = [0] * alpha
        self.cum = [0] * (alpha + 1)
        self.coarse = [0] * 64
        self.rebuild()

    def rebuild(self):
        alpha = self.alpha
        weights = [c * 20 + 1 for c in self.counts]
        total = sum(weights)
        scale = ((4096 - alpha) << 20) // total
        ssum = 0
        for i in range(alpha):
            f = 1 + ((weights[i] * scale) >> 20)
            self.freq[i] = f
            ssum += f
        if ssum > 4096:
            excess = ssum - 4096
            for i in range(alpha):
                if excess <= 0:
                    break
                dec = (excess * self.freq[i]) // ssum
                if dec > self.freq[i] - 1:
                    dec = self.freq[i] - 1
                self.freq[i] -= dec
                excess -= dec
            for i in range(alpha):
                if excess <= 0:
                    break
                if self.freq[i] > 1:
                    self.freq[i] -= 1
                    excess -= 1
        elif ssum < 4096:
            bi = max(range(alpha), key=lambda j: (self.counts[j], -j))
            self.freq[bi] += 4096 - ssum
        run = 0
        for i in range(alpha):
            self.cum[i] = run
            run += self.freq[i]
        self.cum[alpha] = 4096
        sym = 0
        for b in range(64):
            while sym + 1 < alpha and self.cum[sym + 1] <= (b << 6):
                sym += 1
            self.coarse[b] = sym
        self.counts = [c * 3 // 4 for c in self.counts]

    def find(self, slot):
        lo = self.coarse[slot >> 6]
        while self.cum[lo + 1] <= slot:
            lo += 1
        return lo


def _rans_encode(symbols_freq_cum):
    """8 interleaved rANS streams; returns (states, stream bytes list)."""
    streams = []
    states = []
    n = len(symbols_freq_cum)
    for s in range(STREAMS):
        x = RANS_L
        buf = bytearray()
        start = n - 1 - ((n - 1 - s) & (STREAMS - 1)) if n else -1
        for i in range(start, -1, -STREAMS):
            f, cum = symbols_freq_cum[i]
            xmax = ((RANS_L >> 12) << 8) * f
            while x >= xmax:
                buf.append(x & 255)
                x >>= 8
            x = ((x // f) << 12) + (x % f) + cum
        buf.reverse()
        streams.append(bytes(buf))
        states.append(x)
    return states, streams


def _pack_streams(states, streams):
    out = bytearray()
    out += struct.pack("<8I", *[len(s) for s in streams])
    out += struct.pack("<8I", *states)
    for s in streams:
        out += s
    return bytes(out)


def _unpack_streams(payload, ip):
    if ip + 64 > len(payload):
        raise ValidationError("neural-arith v7: truncated stream header")
    slen = struct.unpack_from("<8I", payload, ip)
    ip += 32
    states = list(struct.unpack_from("<8I", payload, ip))
    ip += 32
    streams = []
    for s in range(STREAMS):
        if ip + slen[s] > len(payload):
            raise ValidationError("neural-arith v7: truncated stream")
        streams.append(payload[ip:ip + slen[s]])
        ip += slen[s]
    return states, streams, slen, ip


# ---------------- BWT path ----------------
def _bwt_encode_py(data, sa, rank):
    n = len(data)
    m = n + 1
    t = [b + 1 for b in data] + [0]
    L = [t[(sa[i] + m - 1) % m] for i in range(m)]
    present = sorted(set(L))
    bitmap = bytearray(33)
    for v in present:
        bitmap[v >> 3] |= 1 << (v & 7)
    lst = list(present)
    pos = {v: i for i, v in enumerate(lst)}
    symbols = []
    zero = 0
    for ch in L:
        p = pos[ch]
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
        for i in range(p + 1):
            pos[lst[i]] = i
    if zero:
        z = zero
        while z > 0:
            symbols.append(0 if z & 1 else 1)
            z = (z - 1) >> 1
    alpha = len(present) + 1
    cdf = _SnapshotCDF(alpha)
    recs = []
    for i, sym in enumerate(symbols):
        if i > 0 and i % SNAPSHOT_SYMBOLS == 0:
            cdf.rebuild()
        recs.append((cdf.freq[sym], cdf.cum[sym]))
        cdf.counts[sym] += 1
    states, streams = _rans_encode(recs)
    chunk = (n + CHAINS - 1) // CHAINS if n else 1
    checkpoints = []
    for c in range(CHAINS):
        end = min(n, (c + 1) * chunk)
        checkpoints.append(rank[end])
    out = bytearray()
    out += struct.pack("<8I", *checkpoints)
    out += bytes(bitmap)
    out += struct.pack("<I", len(symbols))
    out += _pack_streams(states, streams)
    return bytes(out)


def _bwt_decode_py(payload, out_len):
    n = out_len
    m = n + 1
    if len(payload) < 32 + 33 + 4:
        raise ValidationError("neural-arith v7: truncated BWT header")
    checkpoints = struct.unpack_from("<8I", payload, 0)
    bitmap = payload[32:65]
    present = [v for v in range(257) if bitmap[v >> 3] >> (v & 7) & 1]
    if 0 not in present or not present:
        raise ValidationError("neural-arith v7: bad BWT alphabet")
    nsyms = struct.unpack_from("<I", payload, 65)[0]
    if nsyms > 2 * m + 16:
        raise ValidationError("neural-arith v7: BWT symbol count over cap")
    states, streams, slen, ip = _unpack_streams(payload, 69)
    if ip != len(payload):
        raise ValidationError("neural-arith v7: trailing BWT bytes")
    alpha = len(present) + 1
    cdf = _SnapshotCDF(alpha)
    spos = [0] * STREAMS
    lst = list(present)
    L = []
    sym_index = 0
    while sym_index < nsyms:
        if sym_index > 0 and sym_index % SNAPSHOT_SYMBOLS == 0:
            cdf.rebuild()
        s = sym_index & (STREAMS - 1)
        x = states[s]
        slot = x & 4095
        sym = cdf.find(slot)
        if sym >= alpha:
            raise ValidationError("neural-arith v7: BWT symbol overrun")
        f = cdf.freq[sym]
        cum = cdf.cum[sym]
        x = f * (x >> 12) + (slot - cum)
        while x < RANS_L:
            byte = streams[s][spos[s]] if spos[s] < slen[s] else 0
            spos[s] += 1
            x = (x << 8) | byte
        states[s] = x
        sym_index += 1
        cdf.counts[sym] += 1
        if sym < 2:
            # run bits: collect full run (peek by decoding ahead is
            # handled by accumulating run state)
            run = 1 if sym == 0 else 2
            mult = 2
            while sym_index < nsyms:
                # decode next symbol to see if run continues; this
                # requires one-symbol lookahead buffer
                if sym_index > 0 and sym_index % SNAPSHOT_SYMBOLS == 0:
                    cdf.rebuild()
                s2 = sym_index & (STREAMS - 1)
                x2 = states[s2]
                slot2 = x2 & 4095
                sym2 = cdf.find(slot2)
                if sym2 >= 2:
                    # push back: store pending symbol
                    pending = (sym2, s2, x2, slot2)
                    break
                f2 = cdf.freq[sym2]
                cum2 = cdf.cum[sym2]
                x2 = f2 * (x2 >> 12) + (slot2 - cum2)
                while x2 < RANS_L:
                    byte = streams[s2][spos[s2]] if spos[s2] < slen[s2] else 0
                    spos[s2] += 1
                    x2 = (x2 << 8) | byte
                states[s2] = x2
                sym_index += 1
                cdf.counts[sym2] += 1
                run += (1 if sym2 == 0 else 2) * mult
                mult <<= 1
                pending = None
            else:
                pending = None
            if len(L) + run > m:
                raise ValidationError("neural-arith v7: BWT run overrun")
            L.extend([lst[0]] * run)
            if pending is not None:
                sym2, s2, x2, slot2 = pending
                f2 = cdf.freq[sym2]
                cum2 = cdf.cum[sym2]
                x2 = f2 * (x2 >> 12) + (slot2 - cum2)
                while x2 < RANS_L:
                    byte = streams[s2][spos[s2]] if spos[s2] < slen[s2] else 0
                    spos[s2] += 1
                    x2 = (x2 << 8) | byte
                states[s2] = x2
                sym_index += 1
                cdf.counts[sym2] += 1
                p = sym2 - 1
                if p >= len(lst):
                    raise ValidationError("neural-arith v7: MTF index overrun")
                ch = lst[p]
                L.append(ch)
                del lst[p]
                lst.insert(0, ch)
            continue
        p = sym - 1
        if p >= len(lst):
            raise ValidationError("neural-arith v7: MTF index overrun")
        ch = lst[p]
        L.append(ch)
        del lst[p]
        lst.insert(0, ch)
        if len(L) > m:
            raise ValidationError("neural-arith v7: BWT length overrun")
    if len(L) != m or L.count(0) != 1:
        raise ValidationError("neural-arith v7: BWT length mismatch")
    counts = [0] * 257
    for c in L:
        counts[c] += 1
    start = [0] * 257
    ssum = 0
    for c in range(257):
        start[c] = ssum
        ssum += counts[c]
    seen = [0] * 257
    lf = [0] * m
    for i, c in enumerate(L):
        lf[i] = start[c] + seen[c]
        seen[c] += 1
    out = bytearray(n)
    chunk = (n + CHAINS - 1) // CHAINS if n else 1
    for c in range(CHAINS):
        startp = c * chunk
        end = min(n, (c + 1) * chunk)
        if startp >= end:
            continue
        idx = checkpoints[c]
        if idx >= m:
            raise ValidationError("neural-arith v7: bad BWT checkpoint")
        for p in range(end - 1, startp - 1, -1):
            v = L[idx]
            if v == 0:
                raise ValidationError("neural-arith v7: sentinel in output")
            out[p] = v - 1
            idx = lf[idx]
    return bytes(out)


# ---------------- LZ symbol path ----------------
_NCTX = 51


def _alpha7():
    return [6] * 12 + [256] * 32 + [64, 64] + [40] * 4 + [16]


class _Tables7:
    def __init__(self):
        self.alpha = _alpha7()
        self.counts = [[1] * 256 for _ in range(_NCTX)]
        self.freq = [[0] * 256 for _ in range(_NCTX)]
        self.cum = [[0] * 257 for _ in range(_NCTX)]
        self.coarse = [[0] * 64 for _ in range(_NCTX)]
        self.dirty = set(range(_NCTX))

    def normalize_ctx(self, c):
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
            bi = 0
            bc = 0
            for i in range(a):
                if self.counts[c][i] > bc:
                    bc = self.counts[c][i]
                    bi = i
            freq[bi] += 4096 - ssum
        run = 0
        for i in range(a):
            self.cum[c][i] = run
            run += freq[i]
        self.cum[c][a] = 4096
        sym = 0
        for b in range(64):
            while sym + 1 < a and self.cum[c][sym + 1] <= (b << 6):
                sym += 1
            self.coarse[c][b] = sym

    def normalize_dirty(self):
        for c in sorted(self.dirty):
            self.normalize_ctx(c)
        self.dirty = set()


def _candidates(data, sa, rank, lcp, pos, reps, maxlen):
    n = len(data)
    cands = []  # (off, len, rep)
    for r in range(4):
        off = reps[r]
        if 0 < off <= pos:
            length = _match_len(data, pos - off, pos, maxlen)
            if length >= 1:
                cands.append((off, length, r))
    r0 = rank[pos]
    # expand left
    min_lcp = 1 << 30
    for r in range(r0 - 1, max(-1, r0 - 25), -1):
        if lcp[r + 1] < min_lcp:
            min_lcp = lcp[r + 1]
        if min_lcp < 4:
            break
        p2 = sa[r]
        if p2 < pos:
            cands.append((pos - p2, min(min_lcp, maxlen), -1))
    min_lcp = 1 << 30
    for r in range(r0 + 1, min(len(sa), r0 + 25)):
        if lcp[r] < min_lcp:
            min_lcp = lcp[r]
        if min_lcp < 4:
            break
        p2 = sa[r]
        if p2 < pos:
            cands.append((pos - p2, min(min_lcp, maxlen), -1))
    # dedupe by off preferring rep, Pareto filter, sort, cap 8
    by_off = {}
    for off, length, rep in cands:
        if off not in by_off or rep >= 0:
            if off not in by_off or length > by_off[off][1] or rep >= 0:
                by_off[off] = (off, length, rep)
    uniq = sorted(by_off.values(), key=lambda c: (-c[1], c[0]))
    kept = []
    for cand in uniq:
        if any(k[1] >= cand[1] and k[0] <= cand[0] for k in kept):
            continue
        kept.append(cand)
        if len(kept) >= 8:
            break
    return kept


def _parse_dp(data, sa, rank, lcp):
    n = len(data)
    INF = 1 << 30
    cost = [INF] * (n + 1)
    back_kind = [0] * (n + 1)
    back_len = [1] * (n + 1)
    back_off = [0] * (n + 1)
    back_rep = [-1] * (n + 1)
    reps_at = [(0, 0, 0, 0)] * (n + 1)
    state_at = [0] * (n + 1)
    cost[0] = 0
    skip_until = 0
    for pos in range(n):
        if cost[pos] >= INF:
            continue
        reps = reps_at[pos]
        state = state_at[pos]
        # literal
        expected = data[pos - reps[0]] if 0 < reps[0] <= pos else -1
        lit_price = _LIT_MATCHED_PRICE if (
            state != 0 and expected >= 0 and data[pos] == expected) \
            else _LIT_PRICE
        nc = cost[pos] + _TYPE_PRICE[state][0] + lit_price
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
                    length = _match_len(data, pos - off, pos, maxlen)
                    if length >= 1:
                        cands.append((off, length, r))
        else:
            cands = _candidates(data, sa, rank, lcp, pos, reps, maxlen)
            if cands:
                bl = max(c[1] for c in cands)
                if bl >= 24:
                    skip_until = pos + bl // 2
        for off, cand_len, rep in cands:
            minlen = 2 if rep >= 0 else 4
            if cand_len < minlen:
                continue
            kind = 2 if rep >= 0 else 1
            lim = min(cand_len, DP_LEN_CAP)
            lengths = list(range(minlen, lim + 1))
            if cand_len > DP_LEN_CAP:
                lengths.append(cand_len)
            slot = _pos_slot(off - 1) if kind == 1 else 0
            for length in lengths:
                tp = _TYPE_PRICE[state][kind] + _len_price(length)
                if kind == 1:
                    tp += _slot_price(slot)
                else:
                    tp += 300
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
    while i > 0:
        length = back_len[i]
        tokens.append((i - length, back_kind[i], length,
                       back_off[i], back_rep[i]))
        i -= length
    tokens.reverse()
    return tokens


def _token_syms7(tok, data, state, prev_match, reps):
    pos, kind, length, off, rep = tok
    type_ = 0 if kind == 0 else (1 if kind == 1 else 2 + rep)
    syms = [(state * 4 + (pos & 3), type_)]
    extra = []
    if kind == 0:
        expected = data[pos - reps[0]] if 0 < reps[0] <= pos else -1
        if prev_match and expected >= 0:
            ctx = 12 + 16 + (expected >> 4)
        else:
            prevb = data[pos - 1] if pos > 0 else 0
            ctx = 12 + (prevb >> 4)
        syms.append((ctx, data[pos]))
        return syms, extra
    lensym = length - 2 if length <= 64 else 63
    syms.append((45 if kind == 2 else 44, lensym))
    if length > 64:
        extra.append((length - 65, 10))
    if kind == 2:
        return syms, extra
    d = off - 1
    slot = _pos_slot(d)
    syms.append((46 + _len_class(length), slot))
    if slot >= 14:
        nbits = (slot >> 1) - 1
        base = (2 | (slot & 1)) << nbits
        ex = d - base
        extra.append((ex >> 4, nbits - 4))
        syms.append((50, ex & 15))
    elif slot >= 4:
        nbits = (slot >> 1) - 1
        base = (2 | (slot & 1)) << nbits
        extra.append((d - base, nbits))
    return syms, extra


def _lz_encode_py(data, sa, rank, lcp):
    tokens = _parse_dp(data, sa, rank, lcp)
    tab = _Tables7()
    recs = []
    extra = bytearray()
    bitbuf = 0
    bitcnt = 0
    state = 0
    prev_match = 0
    reps = [0, 0, 0, 0]
    tab.normalize_dirty()
    for tok in tokens:
        syms, textra = _token_syms7(tok, data, state, prev_match, reps)
        for ctx, sym in syms:
            if recs and len(recs) % CORRECTION_SYMBOLS == 0:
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
    states, streams = _rans_encode(recs)
    out = bytearray()
    out += struct.pack("<II", len(recs), len(extra))
    out += _pack_streams(states, streams)
    out += bytes(extra)
    return bytes(out)


def _lz_decode_py(payload, out_len):
    if len(payload) < 8:
        raise ValidationError("neural-arith v7: truncated LZ header")
    nsyms, extra_len = struct.unpack_from("<II", payload, 0)
    states, streams, slen, ip = _unpack_streams(payload, 8)
    if ip + extra_len != len(payload):
        raise ValidationError("neural-arith v7: LZ length mismatch")
    extra = payload[ip:ip + extra_len]
    tab = _Tables7()
    tab.normalize_dirty()
    spos = [0] * STREAMS
    sym_index = 0
    bitbuf = 0
    bitcnt = 0
    extra_pos = 0
    out = bytearray()
    state = 0
    prev_match = 0
    reps = [0, 0, 0, 0]

    def dec_sym(ctx):
        nonlocal sym_index
        if sym_index > 0 and sym_index % CORRECTION_SYMBOLS == 0:
            tab.normalize_dirty()
        s = sym_index & (STREAMS - 1)
        x = states[s]
        slot = x & 4095
        lo = tab.coarse[ctx][slot >> 6]
        while tab.cum[ctx][lo + 1] <= slot:
            lo += 1
        sym = lo
        x = tab.freq[ctx][sym] * (x >> 12) + (slot - tab.cum[ctx][sym])
        while x < RANS_L:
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

    while len(out) < out_len:
        pos = len(out)
        type_ = dec_sym(state * 4 + (pos & 3))
        if type_ == 0:
            expected = out[pos - reps[0]] if 0 < reps[0] <= pos else -1
            if prev_match and expected >= 0:
                ctx = 12 + 16 + (expected >> 4)
            else:
                prevb = out[pos - 1] if pos > 0 else 0
                ctx = 12 + (prevb >> 4)
            byte = dec_sym(ctx)
            out.append(byte)
            state = 0
            prev_match = 0
            continue
        if type_ > 5:
            raise ValidationError("neural-arith v7: bad token type")
        kind = 1 if type_ == 1 else 2
        rep = type_ - 2 if type_ >= 2 else -1
        lensym = dec_sym(45 if kind == 2 else 44)
        length = lensym + 2 if lensym < 63 else 65 + dec_extra(10)
        if kind == 2:
            if reps[rep] <= 0:
                raise ValidationError("neural-arith v7: bad rep offset")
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
                raise ValidationError("neural-arith v7: bad offset")
            reps = [off, reps[0], reps[1], reps[2]]
            state = 1
        if length < 2 or length > MAX_MATCH or pos + length > out_len:
            raise ValidationError("neural-arith v7: bad match length")
        for _ in range(length):
            out.append(out[pos - off])
            pos += 1
        prev_match = 1
        if sym_index > nsyms + 4:
            raise ValidationError("neural-arith v7: symbol overrun")
    if sym_index != nsyms:
        raise ValidationError("neural-arith v7: symbol count mismatch")
    return bytes(out)


def _sample_mean_match(data, sa, rank, lcp):
    total = 0
    count = 0
    for pos in range(0, len(data), 64):
        r0 = rank[pos]
        best = 0
        min_lcp = 1 << 30
        for r in range(r0 - 1, max(-1, r0 - 25), -1):
            if lcp[r + 1] < min_lcp:
                min_lcp = lcp[r + 1]
            if min_lcp < 4:
                break
            if sa[r] < pos and min_lcp > best:
                best = min_lcp
        min_lcp = 1 << 30
        for r in range(r0 + 1, min(len(sa), r0 + 25)):
            if lcp[r] < min_lcp:
                min_lcp = lcp[r]
            if min_lcp < 4:
                break
            if sa[r] < pos and min_lcp > best:
                best = min_lcp
        total += min(best, 1024)
        count += 1
    return total // count if count else 0


def _encode_block_py(data, mode):
    if not data:
        return b"\x00"
    t = [b + 1 for b in data] + [0]
    sa = _build_sa(t)
    rank, lcp = _rank_lcp(t, sa)
    if mode == "bwt":
        return b"\x00" + _bwt_encode_py(data, sa, rank)
    if mode == "lz":
        return b"\x01" + _lz_encode_py(data, sa, rank, lcp)
    bwt = _bwt_encode_py(data, sa, rank)
    if _sample_mean_match(data, sa, rank, lcp) <= 24:
        # Screened: sampled longest-match mean <= 24 predicts BWT
        # wins (measured on both corpora + synthetic classes);
        # skipping the LZ DP is what makes unified encode soar.
        return b"\x00" + bwt
    lz = _lz_encode_py(data, sa, rank, lcp)
    if len(bwt) <= len(lz):
        return b"\x00" + bwt
    return b"\x01" + lz


def _decode_block_py(payload, out_len):
    if out_len == 0:
        return b""
    if not payload:
        raise ValidationError("neural-arith v7: empty segment")
    path = payload[0]
    if path == 0:
        return _bwt_decode_py(payload[1:], out_len)
    if path == 1:
        return _lz_decode_py(payload[1:], out_len)
    raise ValidationError("neural-arith v7: bad segment path")


# ---------------- native accelerator ----------------
def _native_v7():
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v7"):
        return None
    lib.mxna_encode_block_v7.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_int]
    lib.mxna_encode_block_v7.restype = ctypes.c_int
    lib.mxna_decode_block_v7.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int]
    lib.mxna_decode_block_v7.restype = ctypes.c_int
    return lib


def native_status() -> dict:
    lib = _native_v7()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


_MODE_NUM = {"unified": 0, "bwt": 1, "lz": 2}


def _encode_block_native(lib, data, mode):
    cap = len(data) + len(data) // 4 + 16384
    out = ctypes.create_string_buffer(cap)
    n = lib.mxna_encode_block_v7(data, len(data), out, cap, _MODE_NUM[mode])
    if n < 0 or (n == 0 and len(data) > 0):
        raise ValidationError(f"neural-arith v7 native encode failed ({n})")
    return out.raw[:n]


def _decode_block_native(lib, payload, out_len):
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block_v7(payload, len(payload), out, out_len)
    if r != 0:
        raise ValidationError(
            f"neural-arith v7 native decode failed ({r}; corrupt)")
    return out.raw[:out_len]


def encode_v7(data, mode="unified", parallel=False, workers=4,
              force_reference=False):
    if mode not in MODES:
        raise ValidationError(f"neural-arith v7 mode must be one of {MODES}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v7 input cap {MAX_INPUT_BYTES} exceeded")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v7()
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
    out += struct.pack(">B", 7)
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
                       "bwt" if p[:1] == b"\x00" else "lz"
                       for p in payloads],
                   "encode_seconds": round(time.perf_counter() - started, 4)})
    return bytes(out), params


def decode_v7(stream, params=None, force_reference=False):
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError(
            "neural-arith v7: bad magic (corrupt or wrong codec)")
    if stream[4] != 7:
        raise ValidationError(
            f"neural-arith v7: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v7: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or \
            n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v7: corrupt block framing")
    pos = 53
    lib = None if force_reference else _native_v7()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v7: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v7: corrupt block lengths")
        payload = stream[pos:pos + plen]
        pos += plen
        if blen == 0:
            continue
        if lib is not None:
            out += _decode_block_native(lib, payload, blen)
        else:
            out += _decode_block_py(payload, blen)
    if len(out) != total_len:
        raise ValidationError("neural-arith v7: length mismatch (corrupt)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith v7: SHA-256 mismatch (corrupt; refused)")
    return bytes(out)
