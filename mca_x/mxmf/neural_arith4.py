"""Neural arithmetic coding v4/v5 — CaSPAC decode-fast modes.

CaSPAC (Causal Snapshot-Priced Adaptive-Correction) is the v0.7
method for mitigating both frozen-snapshot ratio loss and
optimal-parsing encode-time loss:

- The price snapshot is causal and encoder-only: token prices come
  from model state adapted through the previous 4 KiB segment.
  No snapshot bytes are stored; the coding model itself keeps
  adapting online and the decoder mirrors that adaptation, so
  there is no frozen-model ratio loss in v4.
- Adaptive correction: EMA literal class prices measured from
  actual emission costs correct snapshot drift during the segment;
  in v5, causal CDF snapshots are rebuilt from counts including
  current-segment symbols every 4096 symbols.
- Accelerated optimal parsing: snapshot prices make DP inner-loop
  pricing table lookups (no model simulation); candidate tries are
  reduced and finder search is skipped inside dominant matches
  (rep candidates only) in accel mode.

Formats:
- v4: v3 token grammar/parsers, literal coder replaced by
  matched-byte adaptive binary trees (prev-byte-class context,
  direct probability storage clamped 32..4064, rate 5), dedicated
  native decoder. Modes: fast (greedy), balanced (optimal DP).
- v5: same tokenization, entropy layer replaced by 4 interleaved
  rANS streams with causal per-segment CDF snapshots (previous
  segment symbol counts; decoder recounts decoded tokens, zero
  snapshot bytes) + adaptive-correction rebuilds. Modes:
  decode-fast (greedy), accel (accelerated DP).

Bit-exact pure-Python reference for the native C accelerator;
v1/v2/v3 streams remain decodable via registry dispatch.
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
from . import neural_arith3 as _v3
from .neural_arith2 import _RCDec, _RCEnc
from .neural_arith3 import (BLOCK_BYTES, DP_LEN_CAP, MAGIC, MAX_INPUT_BYTES,
                            MAX_MATCH, SEG_BYTES, TRIES6, WINDOW, _Finder,
                            _Snap, _bit_price, _flag_ctx, _len_class,
                            _match_len, _pos_slot)

V5_SEG_BYTES = 65536
V5_CORRECTION_SYMBOLS = 4096
V5_NCTX = 51
V5_L = 1 << 23
MODES_V4 = ("fast", "balanced")
MODES_V5 = ("decode-fast", "accel")
PINNED_V4 = {
    "format_version": 4,
    "model": "caspac-matched-literal-tree-v4",
    "grammar": "v3 tiered-length+pos-slot-offset+aligned-low4",
    "literal": "matched-byte adaptive binary tree, prev-byte-class ctx",
    "prob_storage": "direct, clamp 32..4064, rate 5",
    "segment_bytes": SEG_BYTES,
    "block_bytes": BLOCK_BYTES,
}
PINNED_V5 = {
    "format_version": 5,
    "model": "caspac-causal-snapshot-rans-v5",
    "entropy": "4 interleaved rANS streams, causal CDF snapshot",
    "snapshot_bytes": 0,
    "correction_symbols": V5_CORRECTION_SYMBOLS,
    "entropy_segment_bytes": V5_SEG_BYTES,
    "segment_bytes": SEG_BYTES,
    "block_bytes": BLOCK_BYTES,
}


class _Model4:
    def __init__(self):
        self.flag3 = [2048] * 1024
        self.len3 = [2048] * 1024
        self.off3 = [2048] * 8192
        self.lit4 = [2048] * 12288
        self.prevb = [0]
        self.reps = [0, 0, 0, 0]
        self.prev_match = 0
        self.state3 = 0


class _Coder4:
    def __init__(self, enc=None, dec=None, capture=None):
        self.m = _Model4()
        self.enc = enc
        self.dec = dec
        self.capture = capture
        self.track_cost = False
        self.lit_cost = 0

    def adaptive(self, tab, idx, bit_in=0):
        p = tab[idx]
        if self.enc is not None:
            bit = bit_in
            if self.capture is None:
                self.enc.encode(bit, p)
        else:
            bit = self.dec.decode(p)
        if self.track_cost and self.enc is not None and tab is self.m.lit4:
            self.lit_cost += _bit_price(p, bit)
        np_ = p + (((bit << 12) - p) >> 5)
        tab[idx] = 32 if np_ < 32 else (4064 if np_ > 4064 else np_)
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
                    if self.capture is None:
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
        base = (m.prevb[0] >> 4) * 768
        node = 1
        byte = 0
        mismatch = False
        matched = m.prev_match and expected >= 0
        for nb in range(8):
            idx = base + node
            match_bit = 0
            if matched and not mismatch:
                match_bit = (expected >> (7 - nb)) & 1
                idx = base + 256 + (match_bit << 8) + node
            bit = self.adaptive(
                m.lit4, idx,
                (byte_in >> (7 - nb)) & 1 if self.enc is not None else 0)
            if matched and not mismatch and bit != match_bit:
                mismatch = True
            node = (node << 1) | bit
            byte = (byte << 1) | bit
        return byte


def _emit_token4(c: _Coder4, data, pos, kind, length, off, rep, lit_price):
    m = c.m
    ps = pos & 3
    if c.capture is not None:
        c.capture.append({
            "pos": pos, "kind": kind, "len": 1 if kind == 0 else length,
            "off": off, "rep": rep, "state": m.state3,
            "prevb": m.prevb[0], "prev_match": m.prev_match,
            "byte": data[pos],
            "expected": data[pos - m.reps[0]] if 0 < m.reps[0] <= pos else -1,
        })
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
        m.prevb[0] = data[pos]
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
    m.prevb[0] = data[pos + length - 1]
    m.prev_match = 1
    return length


def _segment_greedy4(c, finder, data, seg_start, seg_len, lit_price):
    m = c.m
    n = len(data)
    snap = _Snap(m, lit_price)
    pos = seg_start
    seg_end = seg_start + seg_len
    while pos < seg_end:
        maxlen = min(n - pos, MAX_MATCH, seg_end - pos)
        cands = finder.candidates(pos, m.reps, maxlen, TRIES6)
        prevb = data[pos - 1] if pos > 0 else 0
        match_flag_price = snap.flag_price(_flag_ctx(m.state3, prevb, pos), 1)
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
        consumed = _emit_token4(c, data, pos, best_kind, best_len, best_off,
                                best_rep, lit_price)
        for k in range(consumed):
            finder.insert(pos + k)
        pos += consumed


def _segment_optimal4(c, finder, data, seg_start, seg_len, lit_price,
                      dp_tries=TRIES6, dp_skip=0):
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
    skip_until = 0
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
        if dp_skip > 0 and i < skip_until:
            cands = []
            for r in range(4):
                off = reps[r]
                if 0 < off <= pos:
                    length = _match_len(data, pos - off, pos, maxlen)
                    if length >= 1 and len(cands) < 16:
                        cands.append([off, length, r])
        else:
            cands = finder.candidates(pos, reps, maxlen, dp_tries)
            if dp_skip > 0 and cands:
                bl = max(cd[1] for cd in cands)
                if bl >= dp_skip:
                    skip_until = i + bl // 2
        for off, cand_len, rep in cands:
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
            rep_extra = (_v3._price_tree(snap.flag3, 288 + (pos & 3) * 8, 2, rep)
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
        _emit_token4(c, data, pos, kind, length, off, rep, lit_price)


def _parse_block_py(data, mode, capture=None):
    """Run v4 parser; returns (coder, payload-or-None)."""
    enc = _RCEnc()
    c = _Coder4(enc=enc, capture=capture)
    finder = _Finder(data)
    lit_price = [[2048] * 256, [2048] * 256]
    for start in range(0, len(data), SEG_BYTES):
        seg_len = min(SEG_BYTES, len(data) - start)
        if mode == "fast":
            _segment_greedy4(c, finder, data, start, seg_len, lit_price)
        elif mode == "accel":
            _segment_optimal4(c, finder, data, start, seg_len, lit_price,
                              dp_tries=32, dp_skip=16)
        else:  # balanced / optimal DP
            _segment_optimal4(c, finder, data, start, seg_len, lit_price)
    return enc.flush()


def _encode_block_v4_py(data, mode):
    return _parse_block_py(data, "fast" if mode == "fast" else "balanced")


def _decode_block_v4_py(payload, out_len):
    dec = _RCDec(payload)
    c = _Coder4(dec=dec)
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
            m.prevb[0] = byte
            pos += 1
            m.state3 = 0
            m.prev_match = 0
            continue
        is_rep = c.adaptive(m.flag3, 256 + m.state3 * 4 + ps)
        if is_rep:
            rep = c.tree(m.flag3, 288 + ps * 8, 2)
            if m.reps[rep] <= 0:
                raise ValidationError("neural-arith v4: bad rep offset (corrupt)")
            off = m.reps[rep]
            length = c.length()
            m.reps = [off] + m.reps[:rep] + m.reps[rep + 1:]
            m.state3 = 2
        else:
            length = c.length()
            off = c.offset(length)
            if off <= 0 or off > pos or off > WINDOW:
                raise ValidationError("neural-arith v4: bad offset (corrupt)")
            m.reps = [off] + m.reps[:3]
            m.state3 = 1
        if length < 2 or length > MAX_MATCH or pos + length > out_len:
            raise ValidationError("neural-arith v4: bad match length (corrupt)")
        for _ in range(length):
            out.append(out[pos - off])
            pos += 1
        m.prevb[0] = out[pos - 1]
        m.prev_match = 1
    return bytes(out)


# ---------------- v5 causal-snapshot rANS ----------------
def _alpha5():
    alpha = [6] * 12 + [256] * 32 + [64, 64] + [40] * 4 + [16]
    assert len(alpha) == V5_NCTX
    return alpha


class _Tables5:
    def __init__(self):
        self.alpha = _alpha5()
        self.counts = [[0] * 256 for _ in range(V5_NCTX)]
        self.freq = [[0] * 256 for _ in range(V5_NCTX)]
        self.cum = [[0] * 257 for _ in range(V5_NCTX)]
        self.coarse = [[0] * 64 for _ in range(V5_NCTX)]

    def uniform(self):
        for c in range(V5_NCTX):
            for i in range(self.alpha[c]):
                self.counts[c][i] = 1

    def normalize(self):
        for c in range(V5_NCTX):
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
                    if self.counts[c][i] >= bc:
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


def _token_syms5(tok):
    """Returns (syms[(ctx,sym)], extra[(val,bits),...])."""
    type_ = 0 if tok["kind"] == 0 else (1 if tok["kind"] == 1 else 2 + tok["rep"])
    syms = [(tok["state"] * 4 + (tok["pos"] & 3), type_)]
    extra = []
    if tok["kind"] == 0:
        if tok["prev_match"] and tok["expected"] >= 0:
            ctx = 12 + 16 + (tok["expected"] >> 4)
        else:
            ctx = 12 + (tok["prevb"] >> 4)
        syms.append((ctx, tok["byte"]))
        return syms, extra
    length = tok["len"]
    lensym = length - 2 if length <= 64 else 63
    syms.append((45 if tok["kind"] == 2 else 44, lensym))
    if length > 64:
        extra.append((length - 65, 10))
    if tok["kind"] == 2:
        return syms, extra
    d = tok["off"] - 1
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


def _count_token5(tab, tok):
    syms, _ = _token_syms5(tok)
    for ctx, sym in syms:
        tab.counts[ctx][sym] += 1


def _encode_block_v5_py(data, mode):
    tokens = []
    _parse_block_py(data, "fast" if mode == "decode-fast" else "accel",
                    capture=tokens)
    prev = _Tables5()
    prev.uniform()
    out = bytearray()
    ti = 0
    n = len(data)
    while ti < len(tokens):
        seg_start = tokens[ti]["pos"]
        tj = ti
        while tj < len(tokens) and tokens[tj]["pos"] < seg_start + V5_SEG_BYTES:
            tj += 1
        tab = _Tables5()
        tab.counts = [list(row) for row in prev.counts]
        tab.normalize()
        syms = []  # (ctx, sym, f, cum)
        extra = bytearray()
        bitbuf = 0
        bitcnt = 0
        for k in range(ti, tj):
            tsyms, textra = _token_syms5(tokens[k])
            for ctx, sym in tsyms:
                if len(syms) > 0 and len(syms) % V5_CORRECTION_SYMBOLS == 0:
                    tab.normalize()
                syms.append((ctx, sym, tab.freq[ctx][sym], tab.cum[ctx][sym]))
                tab.counts[ctx][sym] += 1
            for val, bits in textra:
                bitbuf |= val << bitcnt
                bitcnt += bits
                while bitcnt >= 8:
                    extra.append(bitbuf & 255)
                    bitbuf >>= 8
                    bitcnt -= 8
        if bitcnt > 0:
            extra.append(bitbuf & 255)
        streams = []
        states = []
        for s in range(4):
            x = V5_L
            buf = bytearray()
            for i in range(len(syms) - 1, -1, -1):
                if (i & 3) != s:
                    continue
                f = syms[i][2]
                cum = syms[i][3]
                xmax = ((V5_L >> 12) << 8) * f
                while x >= xmax:
                    buf.append(x & 255)
                    x >>= 8
                x = ((x // f) << 12) + (x % f) + cum
            buf.reverse()
            streams.append(bytes(buf))
            states.append(x)
        seg_out_len = (tokens[tj]["pos"] if tj < len(tokens) else n) - seg_start
        out += struct.pack("<11I", seg_out_len, len(syms),
                           *[len(st) for st in streams], *states, len(extra))
        for st in streams:
            out += st
        out += extra
        prev = _Tables5()
        for k in range(ti, tj):
            _count_token5(prev, tokens[k])
        ti = tj
    return bytes(out)


def _decode_block_v5_py(payload, out_len):
    prev = _Tables5()
    prev.uniform()
    ip = 0
    out = bytearray()
    pos = 0
    state3 = 0
    prev_match = 0
    reps = [0, 0, 0, 0]

    def corrupt(msg):
        raise ValidationError(f"neural-arith v5: {msg} (corrupt stream)")

    while pos < out_len:
        if ip + 44 > len(payload):
            corrupt("truncated segment header")
        header = struct.unpack_from("<11I", payload, ip)
        ip += 44
        seg_out_len, nsym = header[0], header[1]
        stream_len = header[2:6]
        states = list(header[6:10])
        extra_len = header[10]
        streams = []
        for s in range(4):
            streams.append(payload[ip:ip + stream_len[s]])
            ip += stream_len[s]
        extra = payload[ip:ip + extra_len]
        ip += extra_len
        if ip > len(payload):
            corrupt("truncated segment payload")
        tab = _Tables5()
        tab.counts = [list(row) for row in prev.counts]
        tab.normalize()
        stream_pos = [0, 0, 0, 0]
        sym_index = 0
        bitbuf = 0
        bitcnt = 0
        extra_pos = 0
        seg_end = pos + seg_out_len
        seg_tokens = []

        def decode_sym(ctx):
            nonlocal sym_index
            if sym_index > 0 and sym_index % V5_CORRECTION_SYMBOLS == 0:
                tab.normalize()
            s = sym_index & 3
            x = states[s]
            slot = x & 4095
            lo = tab.coarse[ctx][slot >> 6]
            while tab.cum[ctx][lo + 1] <= slot:
                lo += 1
            sym = lo
            x = tab.freq[ctx][sym] * (x >> 12) + (slot - tab.cum[ctx][sym])
            while x < V5_L:
                byte = (streams[s][stream_pos[s]]
                        if stream_pos[s] < stream_len[s] else 0)
                stream_pos[s] += 1
                x = (x << 8) | byte
            states[s] = x
            sym_index += 1
            tab.counts[ctx][sym] += 1
            return sym

        def read_extra(nbits):
            nonlocal bitbuf, bitcnt, extra_pos
            while bitcnt < nbits:
                byte = extra[extra_pos] if extra_pos < extra_len else 0
                extra_pos += 1
                bitbuf |= byte << bitcnt
                bitcnt += 8
            val = bitbuf & ((1 << nbits) - 1)
            bitbuf >>= nbits
            bitcnt -= nbits
            return val

        while pos < seg_end:
            tok = {"pos": pos, "state": state3,
                   "prevb": out[pos - 1] if pos > 0 else 0,
                   "prev_match": prev_match}
            type_ = decode_sym(state3 * 4 + (pos & 3))
            if type_ == 0:
                expb = out[pos - reps[0]] if 0 < reps[0] <= pos else -1
                tok.update(kind=0, len=1, off=0, rep=-1, expected=expb)
                if prev_match and expb >= 0:
                    ctx = 12 + 16 + (expb >> 4)
                else:
                    ctx = 12 + ((out[pos - 1] if pos > 0 else 0) >> 4)
                byte = decode_sym(ctx)
                tok["byte"] = byte
                out.append(byte)
                pos += 1
                state3 = 0
                prev_match = 0
            else:
                rep = type_ - 2 if type_ >= 2 else -1
                tok.update(kind=1 if type_ == 1 else 2, rep=rep, byte=0,
                           expected=-1)
                lensym = decode_sym(44 if type_ == 1 else 45)
                length = lensym + 2 if lensym < 63 else 65 + read_extra(10)
                tok["len"] = length
                if type_ >= 2:
                    if reps[rep] <= 0:
                        corrupt("bad rep offset")
                    off = reps[rep]
                    reps = [off] + reps[:rep] + reps[rep + 1:]
                    state3 = 2
                else:
                    oslot = decode_sym(46 + _len_class(length))
                    if oslot < 4:
                        off = oslot + 1
                    elif oslot >= 14:
                        nbits = (oslot >> 1) - 1
                        base = (2 | (oslot & 1)) << nbits
                        high = read_extra(nbits - 4)
                        low = decode_sym(50)
                        off = base + (high << 4) + low + 1
                    else:
                        nbits = (oslot >> 1) - 1
                        base = (2 | (oslot & 1)) << nbits
                        off = base + read_extra(nbits) + 1
                    if off <= 0 or off > pos or off > WINDOW:
                        corrupt("bad offset")
                    reps = [off] + reps[:3]
                    state3 = 1
                tok["off"] = off
                if length < 2 or length > MAX_MATCH or pos + length > out_len:
                    corrupt("bad match length")
                for _ in range(length):
                    out.append(out[pos - off])
                    pos += 1
                prev_match = 1
            seg_tokens.append(tok)
            if sym_index > nsym + 4:
                corrupt("symbol count overrun")
        if sym_index != nsym:
            corrupt("symbol count mismatch")
        prev = _Tables5()
        for tok in seg_tokens:
            _count_token5(prev, tok)
    if pos != out_len:
        corrupt("length mismatch")
    return bytes(out)


# ---------------- native accelerator ----------------
def _native_v45():
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v5"):
        return None
    lib.mxna_encode_block_v4.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_int]
    lib.mxna_encode_block_v4.restype = ctypes.c_int
    lib.mxna_decode_block_v4.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int]
    lib.mxna_decode_block_v4.restype = ctypes.c_int
    lib.mxna_encode_block_v5.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int,
                                         ctypes.c_int]
    lib.mxna_encode_block_v5.restype = ctypes.c_int
    lib.mxna_decode_block_v5.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_int, ctypes.c_int]
    lib.mxna_decode_block_v5.restype = ctypes.c_int
    return lib


def native_status() -> dict:
    lib = _native_v45()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


def _encode_block_native(lib, data, version, mode):
    out = ctypes.create_string_buffer(len(data) + 8192)
    if version == 4:
        n = lib.mxna_encode_block_v4(data, len(data), out, len(data) + 8192,
                                     0 if mode == "fast" else 1)
    else:
        n = lib.mxna_encode_block_v5(
            data, len(data), out, len(data) + 8192,
            0 if mode == "decode-fast" else 4, 1, V5_SEG_BYTES)
    if n < 0 or (n == 0 and len(data) > 0):
        raise ValidationError(
            f"neural-arith v{version} native encode failed ({n})")
    return out.raw[:n]


def _decode_block_native(lib, payload, out_len, version):
    out = ctypes.create_string_buffer(max(1, out_len))
    if version == 4:
        r = lib.mxna_decode_block_v4(payload, len(payload), out, out_len)
    else:
        r = lib.mxna_decode_block_v5(payload, len(payload), out, out_len,
                                     1, V5_SEG_BYTES)
    if r != 0:
        raise ValidationError(
            f"neural-arith v{version} native decode failed ({r}; corrupt)")
    return out.raw[:out_len]


def _encode(data, version, mode, parallel, workers, force_reference):
    modes = MODES_V4 if version == 4 else MODES_V5
    if mode not in modes:
        raise ValidationError(
            f"neural-arith v{version} mode must be one of {modes}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v{version} input cap {MAX_INPUT_BYTES} exceeded")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v45()
    if lib is not None:
        if parallel and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                payloads = list(ex.map(
                    lambda b: _encode_block_native(lib, b, version, mode),
                    blocks))
        else:
            payloads = [_encode_block_native(lib, b, version, mode)
                        for b in blocks]
        engine = "native"
    else:
        if version == 4:
            payloads = [_encode_block_v4_py(b, mode) for b in blocks]
        else:
            payloads = [_encode_block_v5_py(b, mode) for b in blocks]
        engine = "python-reference"
    out = bytearray()
    out += MAGIC
    out += struct.pack(">B", version)
    out += struct.pack(">Q", len(data))
    out += hashlib.sha256(data).digest()
    out += struct.pack(">II", BLOCK_BYTES, len(blocks))
    for block, payload in zip(blocks, payloads):
        out += struct.pack(">II", len(block), len(payload))
        out += payload
    params = dict(PINNED_V4 if version == 4 else PINNED_V5)
    params.update({"mode": mode, "engine": engine,
                   "parallel": bool(parallel and len(blocks) > 1),
                   "blocks": len(blocks),
                   "encode_seconds": round(time.perf_counter() - started, 4)})
    return bytes(out), params


def encode_v4(data, mode="balanced", parallel=False, workers=4,
              force_reference=False):
    return _encode(data, 4, mode, parallel, workers, force_reference)


def encode_v5(data, mode="decode-fast", parallel=False, workers=4,
              force_reference=False):
    return _encode(data, 5, mode, parallel, workers, force_reference)


def _decode(stream, version, force_reference):
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError(
            f"neural-arith v{version}: bad magic (corrupt or wrong codec)")
    if stream[4] != version:
        raise ValidationError(
            f"neural-arith v{version}: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError(f"neural-arith v{version}: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError(f"neural-arith v{version}: corrupt block framing")
    pos = 53
    lib = None if force_reference else _native_v45()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError(f"neural-arith v{version}: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError(f"neural-arith v{version}: corrupt block lengths")
        payload = stream[pos:pos + plen]
        pos += plen
        if blen == 0:
            continue
        if lib is not None:
            out += _decode_block_native(lib, payload, blen, version)
        elif version == 4:
            out += _decode_block_v4_py(payload, blen)
        else:
            out += _decode_block_v5_py(payload, blen)
    if len(out) != total_len:
        raise ValidationError(f"neural-arith v{version}: length mismatch (corrupt)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            f"neural-arith v{version}: SHA-256 mismatch (corrupt; refused)")
    return bytes(out)


def decode_v4(stream, params=None, force_reference=False):
    return _decode(stream, 4, force_reference)


def decode_v5(stream, params=None, force_reference=False):
    return _decode(stream, 5, force_reference)
