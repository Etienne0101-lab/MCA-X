"""Neural arithmetic coding v3 — price-based optimal parser.

Bit-exact pure-Python reference for the native C accelerator
(mca_x/mxmf/native/mxna.c, mxna_encode_block_v3). Grammar v3:
is_match / literal(match-expected) / is_rep / rep-index+length /
length+offset, with tiered length coding, LZMA-style pos-slot
offset coding (length-class slot contexts, aligned low bits),
state x pos-state x prev-byte flag contexts, rate-5 adaptive
flag/length/offset tables, and the v2 integer context mixer with
order-4 / sparse-order-6 tables dropped (A/B ratio-neutral).

Parsers (identical grammar; decoder needs no prices):
- mode="optimal": dynamic-programming shortest-path parse over
  literal/match/rep tokens. Prices (1/256 bit, integer log) come
  from a frozen snapshot of the adaptive tables refreshed every
  4 KiB segment, plus EMA literal class prices measured from actual
  literal bit costs during emission. Rep-state is carried on the
  best path per position (LZMA optimum-array style), so the parse
  is optimal under the snapshot price model and that state
  approximation — not a claim of global optimality under the true
  adaptive model.
- mode="fast": greedy price-scored parser with lazy evaluation
  (encode-time parity class; ratio below optimal).

Match finding: hash6 chain (256 tries, aggressive adaptive
breaks) + hash4 chain (16 tries), repeat offsets, incremental
Pareto candidate insertion (cap 16). Integer-only throughout:
native and reference produce identical bytes (tested). v1/v2
streams remain decodable via registry dispatch in codecs.py.
Design/A-B evidence: docs/NEURAL_CODEC_RESEARCH.md.
"""
from __future__ import annotations
import ctypes
import hashlib
import struct
import time
from concurrent.futures import ThreadPoolExecutor

from ..util import ValidationError
from . import neural_arith2 as _v2
from .neural_arith2 import _RCDec, _RCEnc, _STRETCH, _clamp12, _h32, _squash

MAGIC = b"MXNA"
FORMAT_VERSION = 3
BLOCK_BYTES = 1024 * 1024
MAX_INPUT_BYTES = 16 * 1024 * 1024
SEG_BYTES = 4096
DP_LEN_CAP = 128
MAX_MATCH = 1024
WINDOW = 1 << 20
TRIES6 = 256
MODES = ("fast", "optimal")
PINNED = {
    "format_version": 3,
    "model": "int-context-mix-lz-v3-optimal-parser",
    "contexts": ["o0", "o1", "o2", "o3", "word", "sparse"],
    "mixer_inputs": 10,
    "skipped_tables": [4, 5],
    "prob_bits": 12,
    "grammar": "tiered-length+pos-slot-offset+aligned-low4",
    "adaptive_rate": 5,
    "segment_bytes": SEG_BYTES,
    "dp_len_cap": DP_LEN_CAP,
    "chain_tries_hash6": TRIES6,
    "chain_tries_hash4": 16,
    "window": WINDOW,
    "max_match": MAX_MATCH,
    "block_bytes": BLOCK_BYTES,
}
_NIN = 10
_NTAB = 8
_TSIZE = _v2.PINNED["table_sizes"]
_HSIZE = 1 << 17
_SKIP = (4, 5)


def _log2_fixed(q: int) -> int:
    """floor(256*log2(q)) by integer repeated squaring (C-identical)."""
    e = q.bit_length() - 1
    x = q << (16 - e)
    frac = 0
    for i in range(7, -1, -1):
        x = (x * x) >> 16
        if x >= 131072:
            x >>= 1
            frac |= 1 << i
    return e * 256 + frac


_PRICE = [0] + [256 * 12 - _log2_fixed(q) for q in range(1, 4097)]


def _bit_price(p1: int, bit: int) -> int:
    return _PRICE[p1 if bit else 4096 - p1]


def _len_class(length: int) -> int:
    return 0 if length <= 2 else (1 if length == 3 else (2 if length == 4 else 3))


def _pos_slot(d: int) -> int:
    if d < 4:
        return d
    fl = d.bit_length() - 1
    return 2 * fl + ((d >> (fl - 1)) & 1)


class _Model3:
    def __init__(self):
        self.tab = [[2048] * s for s in _TSIZE]
        self.W = [[(1 << 16) // _NIN] * _NIN for _ in range(512)]
        self.apm = [[j * 64 + 32 for j in range(64)] for _ in range(64)]
        self.apm2 = [[j * 64 + 32 for j in range(64)] for _ in range(16)]
        self.flag3 = [2048] * 1024
        self.len3 = [2048] * 1024
        self.off3 = [2048] * 8192
        self.prevb = [0] * 8
        self.wordh = 0
        self.reps = [0, 0, 0, 0]
        self.prev_match = 0
        self.state3 = 0

    def advance(self, byte):
        if (97 <= byte <= 122) or (65 <= byte <= 90):
            self.wordh = (self.wordh * 31 + (byte | 32)) & 0xFFFFFFFF
        elif byte in (32, 10):
            self.wordh = 0
        self.prevb = [byte] + self.prevb[:7]


class _Coder3:
    def __init__(self, enc=None, dec=None):
        self.m = _Model3()
        self.enc = enc
        self.dec = dec
        self.track_cost = False
        self.lit_cost = 0

    def adaptive(self, tab, idx, bit_in=0):
        p = _clamp12(tab[idx] & 4095)
        if self.enc is not None:
            bit = bit_in
            self.enc.encode(bit, p)
        else:
            bit = self.dec.decode(p)
        e = tab[idx]
        pp, cnt = e & 4095, e >> 12
        np_ = _clamp12(pp + (((bit << 12) - pp) >> 5))
        if cnt < 15:
            cnt += 1
        tab[idx] = (cnt << 12) | np_
        return bit

    def tree(self, tab, base, bits, v_in=0):
        node = 1
        for i in range(bits - 1, -1, -1):
            bit = self.adaptive(tab, base + node,
                                ((v_in >> i) & 1) if self.enc is not None else 0)
            node = (node << 1) | bit
        return node - (1 << bits)

    def length(self, len_in=0):
        m = self.m
        hi = self.adaptive(m.len3, 0,
                           1 if (self.enc is not None and len_in >= 10) else 0)
        if not hi:
            return self.tree(m.len3, 32, 3,
                             len_in - 2 if self.enc is not None else 0) + 2
        hi2 = self.adaptive(m.len3, 16,
                            1 if (self.enc is not None and len_in >= 18) else 0)
        if not hi2:
            return self.tree(m.len3, 160, 3,
                             len_in - 10 if self.enc is not None else 0) + 10
        v = len_in - 18 if self.enc is not None else 0
        slot = 0
        if self.enc is not None:
            while (1 << (slot + 1)) <= v + 1:
                slot += 1
        slot = self.tree(m.len3, 288, 4, slot)
        rem = 0
        for i in range(slot - 1, -1, -1):
            b = self.adaptive(
                m.len3, 544 + slot * 16 + i,
                ((v + 1 - (1 << slot)) >> i) & 1 if self.enc is not None else 0)
            rem = (rem << 1) | b
        return 18 + (1 << slot) - 1 + rem

    def offset(self, length, off_in=0):
        m = self.m
        d = off_in - 1 if self.enc is not None else 0
        slot = _pos_slot(d) if self.enc is not None else 0
        slot = self.tree(m.off3, _len_class(length) * 128, 6, slot)
        if slot < 4:
            return slot + 1
        nbits = (slot >> 1) - 1
        base = (2 | (slot & 1)) << nbits
        extra = d - base if self.enc is not None else 0
        if slot >= 14:
            high = 0
            for i in range(nbits - 1, 3, -1):
                if self.enc is not None:
                    bit = (extra >> i) & 1
                    self.enc.encode(bit, 2048)
                else:
                    bit = self.dec.decode(2048)
                high = (high << 1) | bit
            node = 1
            low = 0
            for i in range(4):
                bit = self.adaptive(
                    m.off3, 4096 + node,
                    (extra >> i) & 1 if self.enc is not None else 0)
                node = (node << 1) | bit
                low |= bit << i
            if self.enc is not None:
                return off_in
            return base + (high << 4) + low + 1
        val = 0
        for i in range(nbits - 1, -1, -1):
            b = self.adaptive(m.off3, 2048 + slot * 16 + i,
                              (extra >> i) & 1 if self.enc is not None else 0)
            val = (val << 1) | b
        return base + val + 1

    def literal(self, byte_in=0, expected=-1):
        m = self.m
        pb = m.prevb
        base = [0, pb[0] << 8,
                _h32((pb[1] << 8) ^ pb[0]),
                _h32((pb[2] << 16) ^ (pb[1] << 8) ^ pb[0]),
                _h32((pb[3] << 24) ^ (pb[2] << 16) ^ (pb[1] << 8) ^ pb[0]),
                _h32((pb[5] << 16) ^ (pb[3] << 8) ^ pb[0]),
                _h32(m.wordh ^ (pb[0] << 4)),
                _h32((pb[7] << 16) ^ (pb[4] << 8) ^ pb[0])]
        w = m.W[(m.prev_match << 8) | pb[0]]
        node = 1
        byte = 0
        for nb in range(8):
            ctx = [0] * _NTAB
            st = [0] * _NIN
            total = 0
            for i in range(_NTAB):
                if i in _SKIP:
                    continue
                c = (base[i] ^ (node * 0x9E37)) & (_TSIZE[i] - 1)
                if i == 0:
                    c = node
                elif i == 1:
                    c = base[i] | node
                ctx[i] = c
                st[i] = _STRETCH[m.tab[i][c] & 4095]
                total += w[i] * st[i]
            if expected >= 0:
                mp = 3200 if ((expected >> (7 - nb)) & 1) else 896
            else:
                mp = 2048
            st[_NTAB] = _STRETCH[mp]
            total += w[_NTAB] * st[_NTAB]
            total += w[_NTAB + 1] * 256
            pmix = _squash(total >> 16)
            bucket = pmix >> 6
            p1 = _clamp12(m.apm[pb[0] >> 2][bucket])
            p = _clamp12(m.apm2[(pb[0] >> 4) & 15][p1 >> 6])
            if self.enc is not None:
                bit = (byte_in >> (7 - nb)) & 1
                self.enc.encode(bit, p)
            else:
                bit = self.dec.decode(p)
            if self.track_cost and self.enc is not None:
                self.lit_cost += _bit_price(p, bit)
            m.apm[pb[0] >> 2][bucket] = _clamp12(
                m.apm[pb[0] >> 2][bucket] + (((bit << 12) - p1) >> 6))
            m.apm2[(pb[0] >> 4) & 15][p1 >> 6] = _clamp12(
                m.apm2[(pb[0] >> 4) & 15][p1 >> 6] + (((bit << 12) - p) >> 6))
            errm = (bit << 12) - pmix
            for i in range(_NIN):
                w[i] += (st[i] * errm) >> 15
            for i in range(_NTAB):
                if i in _SKIP:
                    continue
                e = m.tab[i][ctx[i]]
                pp, cnt = e & 4095, e >> 12
                rate = 1 + (4 if cnt > 10 else (cnt >> 2))
                np_ = _clamp12(pp + (((bit << 12) - pp) >> rate))
                if cnt < 15:
                    cnt += 1
                m.tab[i][ctx[i]] = (cnt << 12) | np_
            node = (node << 1) | bit
            byte = (byte << 1) | bit
        return byte


def _flag_ctx(state, prevb, pos):
    return ((state * 4 + (pos & 3)) << 4) | (prevb >> 4)


def _emit_token(c: _Coder3, data, pos, kind, length, off, rep, lit_price):
    m = c.m
    ps = pos & 3
    fctx = _flag_ctx(m.state3, m.prevb[0], pos)
    if kind == 0:
        c.adaptive(m.flag3, fctx, 0)
        expected = data[pos - m.reps[0]] if 0 < m.reps[0] <= pos else -1
        prevb = m.prevb[0]
        c.track_cost = True
        c.lit_cost = 0
        c.literal(data[pos], expected)
        c.track_cost = False
        if lit_price is not None:
            eq = 1 if (expected >= 0 and data[pos] == expected) else 0
            cls = ((prevb >> 4) << 4) | (data[pos] >> 4)
            delta = c.lit_cost - lit_price[eq][cls]
            lit_price[eq][cls] += (delta >> 3) if delta >= 0 else -((-delta) >> 3)
        m.advance(data[pos])
        m.state3 = 0
        m.prev_match = 0
        return 1
    c.adaptive(m.flag3, fctx, 1)
    c.adaptive(m.flag3, 256 + m.state3 * 4 + ps, 1 if kind == 2 else 0)
    if kind == 2:
        c.tree(m.flag3, 288 + ps * 8, 2, rep)
        c.length(length)
        o = m.reps[rep]
        m.reps = [o] + m.reps[:rep] + m.reps[rep + 1:]
        m.state3 = 2
    else:
        c.length(length)
        c.offset(length, off)
        m.reps = [off] + m.reps[:3]
        m.state3 = 1
    for i in range(length):
        m.advance(data[pos + i])
    m.prev_match = 1
    return length


# ---------------- price snapshot ----------------
def _price_tree(tab, base, bits, v):
    node = 1
    total = 0
    for i in range(bits - 1, -1, -1):
        bit = (v >> i) & 1
        total += _bit_price(_clamp12(tab[base + node] & 4095), bit)
        node = (node << 1) | bit
    return total


class _Snap:
    def __init__(self, m: _Model3, lit_price):
        self.flag3 = list(m.flag3)
        self.len3 = list(m.len3)
        self.off3 = list(m.off3)
        self.lit_price = [list(lit_price[0]), list(lit_price[1])]
        self.len_price = [0, 0] + [self._price_length(l) for l in range(2, 274)]
        self.slot_price = [[_price_tree(self.off3, lc * 128, 6, slot)
                            for slot in range(40)] for lc in range(4)]
        self.extra_price = [[[_bit_price(
            _clamp12(self.off3[2048 + slot * 16 + i] & 4095), b)
            for b in range(2)] for i in range(20)] for slot in range(40)]
        self.align_price = []
        for v in range(16):
            node = 1
            total = 0
            for i in range(4):
                bit = (v >> i) & 1
                total += _bit_price(_clamp12(self.off3[4096 + node] & 4095), bit)
                node = (node << 1) | bit
            self.align_price.append(total)

    def _price_length(self, length):
        total = _bit_price(_clamp12(self.len3[0] & 4095), 1 if length >= 10 else 0)
        if length < 10:
            return total + _price_tree(self.len3, 32, 3, length - 2)
        total += _bit_price(_clamp12(self.len3[16] & 4095),
                             1 if length >= 18 else 0)
        if length < 18:
            return total + _price_tree(self.len3, 160, 3, length - 10)
        v = length - 18
        slot = 0
        while (1 << (slot + 1)) <= v + 1:
            slot += 1
        total += _price_tree(self.len3, 288, 4, slot)
        for i in range(slot - 1, -1, -1):
            total += _bit_price(
                _clamp12(self.len3[544 + slot * 16 + i] & 4095),
                (v + 1 - (1 << slot)) >> i & 1)
        return total

    def len_price_of(self, length):
        return self.len_price[length] if length <= 273 else self._price_length(length)

    def flag_price(self, idx, bit):
        return _bit_price(_clamp12(self.flag3[idx] & 4095), bit)

    def offset_price(self, length, off):
        d = off - 1
        slot = _pos_slot(d)
        total = self.slot_price[_len_class(length)][slot]
        if slot < 4:
            return total
        nbits = (slot >> 1) - 1
        base = (2 | (slot & 1)) << nbits
        extra = d - base
        if slot >= 14:
            return total + (nbits - 4) * 256 + self.align_price[extra & 15]
        for i in range(nbits - 1, -1, -1):
            total += self.extra_price[slot][i][(extra >> i) & 1]
        return total

    def token_price(self, pos, state, kind, length, off, rep):
        ps = pos & 3
        total = self.flag_price(256 + state * 4 + ps, 1 if kind == 2 else 0)
        if kind == 2:
            total += _price_tree(self.flag3, 288 + ps * 8, 2, rep)
            total += self.len_price_of(length)
            return total
        total += self.len_price_of(length)
        total += self.offset_price(length, off)
        return total

    def literal_price(self, data, pos, state, reps):
        prevb = data[pos - 1] if pos > 0 else 0
        expected = data[pos - reps[0]] if 0 < reps[0] <= pos else -1
        eq = 1 if (expected >= 0 and data[pos] == expected) else 0
        cls = ((prevb >> 4) << 4) | (data[pos] >> 4)
        return (self.lit_price[eq][cls] +
                self.flag_price(_flag_ctx(state, prevb, pos), 0))


# ---------------- match finding ----------------
def _hash4(data, pos):
    return _h32(struct.unpack_from("<I", data, pos)[0]) & (_HSIZE - 1)


def _load6(data, pos):
    return int.from_bytes(data[pos:pos + 6], "little")


def _hash6(data, pos):
    key = _load6(data, pos)
    return _h32((key ^ (key >> 32)) & 0xFFFFFFFF) & ((1 << 18) - 1)


def _match_len(data, cand, pos, maxlen):
    length = 0
    while length < maxlen and data[cand + length] == data[pos + length]:
        length += 1
    return length


class _Finder:
    def __init__(self, data):
        self.data = data
        self.n = len(data)
        self.head4 = [-1] * _HSIZE
        self.chain4 = [-1] * max(1, self.n)
        self.head6 = [-1] * (1 << 18)
        self.chain6 = [-1] * max(1, self.n)

    def insert(self, pos):
        if pos + 4 <= self.n:
            h = _hash4(self.data, pos)
            self.chain4[pos] = self.head4[h]
            self.head4[h] = pos
        if pos + 6 <= self.n:
            h = _hash6(self.data, pos)
            self.chain6[pos] = self.head6[h]
            self.head6[h] = pos

    def candidates(self, pos, reps, maxlen, tries6):
        data, n = self.data, self.n
        out = []  # [off, len, rep]
        for r in range(4):
            off = reps[r]
            if 0 < off <= pos:
                length = _match_len(data, pos - off, pos, maxlen)
                if length >= 1 and len(out) < 16:
                    out.append([off, length, r])
        rep_count = len(out)
        best_new_len = 0

        def insert_new(off, length):
            for j in range(rep_count, len(out)):
                if out[j][1] >= length and out[j][0] <= off:
                    return
            kept = out[:rep_count] + [c for c in out[rep_count:]
                                      if not (length >= c[1] and off <= c[0])]
            out[:] = kept
            if len(out) < 16:
                out.append([off, length, -1])

        if pos + 6 <= n and maxlen >= 6:
            cand = self.head6[_hash6(data, pos)]
            kp = _load6(data, pos)
            tries = 0
            while cand >= 0 and tries < tries6 and pos - cand <= WINDOW:
                if best_new_len >= maxlen:
                    break
                if tries >= 16 and best_new_len >= 24:
                    break
                if tries >= 32 and best_new_len >= 8:
                    break
                if tries >= 48 and best_new_len >= 12:
                    break
                if tries >= 64 and best_new_len >= 6:
                    break
                if tries >= 128:
                    break
                if _load6(data, cand) == kp and (
                        best_new_len < 6 or
                        data[cand + best_new_len] == data[pos + best_new_len]):
                    length = 6 + _match_len(data, cand + 6, pos + 6, maxlen - 6)
                    if length > best_new_len:
                        best_new_len = length
                    insert_new(pos - cand, length)
                cand = self.chain6[cand]
                tries += 1
        if pos + 4 <= n and maxlen >= 4:
            cand = self.head4[_hash4(data, pos)]
            tries = 0
            while cand >= 0 and tries < 16 and pos - cand <= WINDOW:
                if best_new_len >= maxlen:
                    break
                if (data[cand:cand + 4] == data[pos:pos + 4] and
                        (best_new_len < 4 or
                         data[cand + best_new_len] == data[pos + best_new_len])):
                    length = 4 + _match_len(data, cand + 4, pos + 4, maxlen - 4)
                    if length > best_new_len:
                        best_new_len = length
                    insert_new(pos - cand, length)
                cand = self.chain4[cand]
                tries += 1
        return out


# ---------------- parsers ----------------
def _segment_optimal(c: _Coder3, finder: _Finder, data, seg_start, seg_len,
                     lit_price):
    m = c.m
    n = len(data)
    snap = _Snap(m, lit_price)
    INF = 1 << 30
    cost = [INF] * (seg_len + 1)
    back_kind = [0] * (seg_len + 1)
    back_len = [1] * (seg_len + 1)
    back_off = [0] * (seg_len + 1)
    back_rep = [-1] * (seg_len + 1)
    reps_at = [[0, 0, 0, 0] for _ in range(seg_len + 1)]
    state_at = [0] * (seg_len + 1)
    cost[0] = 0
    reps_at[0] = list(m.reps)
    state_at[0] = m.state3
    for i in range(seg_len):
        pos = seg_start + i
        if cost[i] >= INF:
            finder.insert(pos)
            continue
        reps = reps_at[i]
        state = state_at[i]
        prevb = data[pos - 1] if pos > 0 else 0
        match_flag_price = snap.flag_price(_flag_ctx(state, prevb, pos), 1)
        nc = cost[i] + snap.literal_price(data, pos, state, reps)
        if nc < cost[i + 1]:
            cost[i + 1] = nc
            back_kind[i + 1] = 0
            back_len[i + 1] = 1
            back_off[i + 1] = 0
            back_rep[i + 1] = -1
            reps_at[i + 1] = list(reps)
            state_at[i + 1] = 0
        maxlen = min(n - pos, MAX_MATCH, seg_len - i)
        for off, cand_len, rep in finder.candidates(pos, reps, maxlen, TRIES6):
            minlen = 2 if rep >= 0 else 4
            if cand_len < minlen:
                continue
            kind = 2 if rep >= 0 else 1
            lim = min(cand_len, DP_LEN_CAP)
            off_price = [0, 0, 0, 0]
            if kind == 1:
                for lc in range(4):
                    off_price[lc] = snap.offset_price(
                        2 if lc == 0 else (3 if lc == 1 else (4 if lc == 2 else 5)),
                        off)
            flag_rep_price = snap.flag_price(
                256 + state * 4 + (pos & 3), 1 if kind == 2 else 0)
            rep_extra = (_price_tree(snap.flag3, 288 + (pos & 3) * 8, 2, rep)
                         if kind == 2 else 0)
            lengths = list(range(minlen, lim + 1))
            if cand_len > DP_LEN_CAP:
                lengths.append(cand_len)
            for length in lengths:
                tp = (match_flag_price + flag_rep_price + rep_extra +
                      snap.len_price_of(length) +
                      (off_price[_len_class(length)] if kind == 1 else 0))
                nc = cost[i] + tp
                j = i + length
                if nc < cost[j]:
                    cost[j] = nc
                    back_kind[j] = kind
                    back_len[j] = length
                    back_off[j] = off
                    back_rep[j] = rep
                    if kind == 2:
                        reps_at[j] = [off] + [reps[r] for r in range(4) if r != rep]
                        state_at[j] = 2
                    else:
                        reps_at[j] = [off, reps[0], reps[1], reps[2]]
                        state_at[j] = 1
        finder.insert(pos)
    tokens = []
    i = seg_len
    while i > 0:
        length = back_len[i]
        tokens.append((seg_start + i - length, back_kind[i], length,
                       back_off[i], back_rep[i]))
        i -= length
    for pos, kind, length, off, rep in reversed(tokens):
        _emit_token(c, data, pos, kind, length, off, rep, lit_price)


def _segment_greedy(c: _Coder3, finder: _Finder, data, seg_start, seg_len,
                    lit_price):
    m = c.m
    n = len(data)
    snap = _Snap(m, lit_price)
    pos = seg_start
    seg_end = seg_start + seg_len
    while pos < seg_end:
        maxlen = min(n - pos, MAX_MATCH, seg_end - pos)
        cands = finder.candidates(pos, m.reps, maxlen, TRIES6)
        prevb = data[pos - 1] if pos > 0 else 0
        match_flag_price = snap.flag_price(
            _flag_ctx(m.state3, prevb, pos), 1)
        best_kind, best_len, best_off, best_rep = 0, 1, 0, -1
        best_saving = 0
        for off, cand_len, rep in cands:
            minlen = 2 if rep >= 0 else 4
            if cand_len < minlen:
                continue
            kind = 2 if rep >= 0 else 1
            for length in (minlen, cand_len, 4, 5, 9, 17):
                if length < minlen or length > cand_len:
                    continue
                lit_sum = sum(snap.literal_price(data, pos + k, 0, m.reps)
                              for k in range(length))
                saving = lit_sum - (match_flag_price + snap.token_price(
                    pos, m.state3, kind, length, off, rep))
                if saving > best_saving:
                    best_saving = saving
                    best_kind, best_len, best_off, best_rep = kind, length, off, rep
        if best_kind != 0 and best_len < maxlen and pos + 1 < seg_end:
            nl = 0
            for _off, cand_len, _rep in finder.candidates(
                    pos + 1, m.reps, maxlen - 1, 32):
                nl = max(nl, cand_len)
            if nl > best_len + 2:
                best_kind, best_len = 0, 1
        consumed = _emit_token(c, data, pos, best_kind, best_len, best_off,
                               best_rep, lit_price)
        for k in range(consumed):
            finder.insert(pos + k)
        pos += consumed


def _encode_block_py(data: bytes, mode: str) -> bytes:
    enc = _RCEnc()
    c = _Coder3(enc=enc)
    finder = _Finder(data)
    lit_price = [[2048] * 256, [2048] * 256]
    for start in range(0, len(data), SEG_BYTES):
        seg_len = min(SEG_BYTES, len(data) - start)
        if mode == "optimal":
            _segment_optimal(c, finder, data, start, seg_len, lit_price)
        else:
            _segment_greedy(c, finder, data, start, seg_len, lit_price)
    return enc.flush()


def _decode_block_py(payload: bytes, out_len: int) -> bytes:
    dec = _RCDec(payload)
    c = _Coder3(dec=dec)
    m = c.m
    out = bytearray()
    pos = 0
    while pos < out_len:
        ps = pos & 3
        is_match = c.adaptive(m.flag3, _flag_ctx(m.state3, m.prevb[0], pos))
        if not is_match:
            expected = out[pos - m.reps[0]] if 0 < m.reps[0] <= pos else -1
            byte = c.literal(0, expected)
            out.append(byte)
            m.advance(byte)
            pos += 1
            m.state3 = 0
            m.prev_match = 0
            continue
        is_rep = c.adaptive(m.flag3, 256 + m.state3 * 4 + ps)
        if is_rep:
            rep = c.tree(m.flag3, 288 + ps * 8, 2)
            if m.reps[rep] <= 0:
                raise ValidationError("neural-arith v3: bad rep offset (corrupt)")
            off = m.reps[rep]
            length = c.length()
            m.reps = [off] + m.reps[:rep] + m.reps[rep + 1:]
            m.state3 = 2
        else:
            length = c.length()
            off = c.offset(length)
            if off <= 0 or off > pos or off > WINDOW:
                raise ValidationError("neural-arith v3: bad offset (corrupt)")
            m.reps = [off] + m.reps[:3]
            m.state3 = 1
        if length < 2 or length > MAX_MATCH or pos + length > out_len:
            raise ValidationError("neural-arith v3: bad match length (corrupt)")
        for _ in range(length):
            byte = out[pos - off]
            out.append(byte)
            m.advance(byte)
            pos += 1
        m.prev_match = 1
    return bytes(out)


# ---------------- native accelerator ----------------
def _native_v3():
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v3"):
        return None
    lib.mxna_encode_block_v3.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_int]
    lib.mxna_encode_block_v3.restype = ctypes.c_int
    lib.mxna_decode_block_v3.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int]
    lib.mxna_decode_block_v3.restype = ctypes.c_int
    return lib


def native_status() -> dict:
    lib = _native_v3()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


def _encode_block_native(lib, data: bytes, mode: str) -> bytes:
    out = ctypes.create_string_buffer(len(data) + 1024)
    n = lib.mxna_encode_block_v3(data, len(data), out, len(data) + 1024,
                                 1 if mode == "optimal" else 0)
    if n <= 0:
        raise ValidationError(f"neural-arith v3 native encode failed ({n})")
    return out.raw[:n]


def _decode_block_native(lib, payload: bytes, out_len: int) -> bytes:
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block_v3(payload, len(payload), out, out_len)
    if r != 0:
        raise ValidationError(
            f"neural-arith v3 native decode failed ({r}; corrupt stream)")
    return out.raw[:out_len]


def encode_v3(data: bytes, mode: str = "optimal", parallel: bool = False,
              workers: int = 4, force_reference: bool = False):
    if mode not in MODES:
        raise ValidationError(f"neural-arith v3 mode must be one of {MODES}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v3 input cap {MAX_INPUT_BYTES} bytes exceeded "
            f"({len(data)})")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v3()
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
    out += struct.pack(">B", FORMAT_VERSION)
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
                   "encode_seconds": round(time.perf_counter() - started, 4)})
    return bytes(out), params


def decode_v3(stream: bytes, params=None, force_reference: bool = False) -> bytes:
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError("neural-arith v3: bad magic (corrupt or wrong codec)")
    if stream[4] != FORMAT_VERSION:
        raise ValidationError(
            f"neural-arith v3: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v3: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v3: corrupt block framing")
    pos = 53
    lib = None if force_reference else _native_v3()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v3: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v3: corrupt block lengths")
        payload = stream[pos:pos + plen]
        pos += plen
        if blen == 0:
            continue
        out += (_decode_block_native(lib, payload, blen) if lib is not None
                else _decode_block_py(payload, blen))
    if len(out) != total_len:
        raise ValidationError("neural-arith v3: length mismatch (corrupt stream)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith v3: SHA-256 mismatch (corrupt stream; refused)")
    return bytes(out)
