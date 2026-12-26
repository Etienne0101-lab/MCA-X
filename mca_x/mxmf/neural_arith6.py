"""Neural arithmetic coding v6 — unified mode (v0.8.0).

One mode collapsing the v3/v4/v5 Pareto frontiers as far as
measured physics allows (docs/NEURAL_CODEC_RESEARCH.md v0.8.0):
v4 token grammar + matched-literal adaptive binary trees (ratio),
accelerated optimal DP (hash6 tries 32, dominant-match finder
skip 24, 17/16-bit hash tables, cached offset prices) for encode,
and binary rANS entropy (8 interleaved streams, 64 KiB entropy
segments) replacing the range coder for decode. The encoder
records (freq, cum) for every adaptive bit, then rANS-encodes
each segment in reverse; the decoder replays the identical
adaptive model forward. No snapshot bytes; integer-only.

Measured honestly against lzma preset 6 (BENCHMARKS.md v0.8.0):
unified is the closest single mode on all three metrics
simultaneously, but does NOT pass the triple gate broadly
(ratio and decode remain below lzma6; encode at/above lzma6
speed at several sizes). ARCHIVAL therefore stays lzma.

Bit-exact pure-Python reference for the native C accelerator;
v1-v5 streams remain decodable via registry dispatch.
"""
from __future__ import annotations
import ctypes
import hashlib
import struct
import time
from concurrent.futures import ThreadPoolExecutor

from ..util import ValidationError
from . import neural_arith2 as _v2
from . import neural_arith4 as _v4
from .neural_arith3 import (BLOCK_BYTES, MAGIC, MAX_INPUT_BYTES, MAX_MATCH,
                            SEG_BYTES, WINDOW, _Finder, _hash4, _hash6,
                            _len_class, _pos_slot)
from .neural_arith4 import _Model4, _segment_greedy4, _segment_optimal4

ENT_SEG_BYTES = 65536
STREAMS = 8
RANS_L = 1 << 23
MODES = ("unified", "optimal", "greedy")
PINNED = {
    "format_version": 6,
    "model": "unified-caspac-binary-rans-v6",
    "grammar": "v3 tiered-length+pos-slot-offset+aligned-low4",
    "literal": "matched-byte adaptive binary tree, prev-byte-class ctx",
    "entropy": "binary rANS, 8 interleaved streams, 64KiB segments",
    "parser": "accelerated optimal DP (tries 32, finder skip 24)",
    "segment_bytes": SEG_BYTES,
    "entropy_segment_bytes": ENT_SEG_BYTES,
    "block_bytes": BLOCK_BYTES,
}


class _Finder6(_Finder):
    """Hash tables sized to match the native v6 finder exactly
    (hash6 17-bit, hash4 16-bit) so candidate sets — and therefore
    output bytes — are identical."""

    def __init__(self, data):
        self.data = data
        self.n = len(data)
        self.head4 = [-1] * (1 << 16)
        self.chain4 = [-1] * max(1, self.n)
        self.head6 = [-1] * (1 << 17)
        self.chain6 = [-1] * max(1, self.n)

    def insert(self, pos):
        if pos + 4 <= self.n:
            h = _hash4(self.data, pos) & ((1 << 16) - 1)
            self.chain4[pos] = self.head4[h]
            self.head4[h] = pos
        if pos + 6 <= self.n:
            h = _hash6(self.data, pos) & ((1 << 17) - 1)
            self.chain6[pos] = self.head6[h]
            self.head6[h] = pos

    def candidates(self, pos, reps, maxlen, tries6):
        # identical logic to _Finder.candidates with masked heads
        orig4, orig6 = _hash4, _hash6
        try:
            import mca_x.mxmf.neural_arith3 as _v3
            _v3._hash4 = lambda d, p: orig4(d, p) & ((1 << 16) - 1)
            _v3._hash6 = lambda d, p: orig6(d, p) & ((1 << 17) - 1)
            return super().candidates(pos, reps, maxlen, tries6)
        finally:
            _v3._hash4, _v3._hash6 = orig4, orig6


class _Coder6(_v4._Coder4):
    """v4 coder recording (freq, cum) per adaptive bit for rANS."""

    def __init__(self):
        super().__init__(enc=object())  # enc non-None selects encode path
        self.bits = []  # (freq, cum)

    def adaptive(self, tab, idx, bit_in=0):
        p = tab[idx]
        bit = bit_in
        self.bits.append((p if bit else 4096 - p, 4096 - p if bit else 0))
        if self.track_cost and tab is self.m.lit4:
            from .neural_arith3 import _bit_price
            self.lit_cost += _bit_price(p, bit)
        np_ = p + (((bit << 12) - p) >> 5)
        tab[idx] = 32 if np_ < 32 else (4064 if np_ > 4064 else np_)
        return bit

    def offset(self, length, off_in=0):
        m = self.m
        d = off_in - 1
        slot = self.tree(m.off3, _len_class(length) * 128, 6, _pos_slot(d))
        if slot < 4:
            return slot + 1
        nbits = (slot >> 1) - 1
        base = (2 | (slot & 1)) << nbits
        extra = d - base
        if slot >= 14:
            for i in range(nbits - 1, 3, -1):
                bit = (extra >> i) & 1
                self.bits.append((2048, 2048 if bit else 0))
            node = 1
            for i in range(4):
                bit = self.adaptive(m.off3, 4096 + node, (extra >> i) & 1)
                node = (node << 1) | bit
            return off_in
        for i in range(nbits - 1, -1, -1):
            self.adaptive(m.off3, 2048 + slot * 16 + i, (extra >> i) & 1)
        return off_in


def _flush_segment(bits, seg_out_len):
    streams = []
    states = []
    for s in range(STREAMS):
        x = RANS_L
        buf = bytearray()
        for i in range(len(bits) - 1, -1, -1):
            if (i & (STREAMS - 1)) != s:
                continue
            f, cum = bits[i]
            xmax = ((RANS_L >> 12) << 8) * f
            while x >= xmax:
                buf.append(x & 255)
                x >>= 8
            x = ((x // f) << 12) + (x % f) + cum
        buf.reverse()
        streams.append(bytes(buf))
        states.append(x)
    out = bytearray()
    out += struct.pack("<2I", seg_out_len, len(bits))
    out += struct.pack("<8I", *[len(st) for st in streams])
    out += struct.pack("<8I", *states)
    for st in streams:
        out += st
    return bytes(out)


def _encode_block_py(data, mode):
    c = _Coder6()
    finder = _Finder6(data)
    lit_price = [[2048] * 256, [2048] * 256]
    out = bytearray()
    seg_start = 0
    for start in range(0, len(data), SEG_BYTES):
        seg_len = min(SEG_BYTES, len(data) - start)
        if mode == "greedy":
            _segment_greedy4(c, finder, data, start, seg_len, lit_price)
        elif mode == "optimal":
            _segment_optimal4(c, finder, data, start, seg_len, lit_price)
        else:  # unified: accelerated optimal DP
            _segment_optimal4(c, finder, data, start, seg_len, lit_price,
                              dp_tries=32, dp_skip=24)
        if start + seg_len - seg_start >= ENT_SEG_BYTES or \
                start + seg_len >= len(data):
            out += _flush_segment(c.bits, start + seg_len - seg_start)
            c.bits = []
            seg_start = start + seg_len
    return bytes(out)


def _decode_block_py(payload, out_len):
    m = _Model4()
    out = bytearray()
    pos = 0
    ip = 0

    def corrupt(msg):
        raise ValidationError(f"neural-arith v6: {msg} (corrupt stream)")

    while pos < out_len:
        if ip + 72 > len(payload):
            corrupt("truncated segment header")
        seg_out_len, nbits = struct.unpack_from("<2I", payload, ip)
        ip += 8
        slen = struct.unpack_from("<8I", payload, ip)
        ip += 32
        states = list(struct.unpack_from("<8I", payload, ip))
        ip += 32
        streams = []
        for s in range(STREAMS):
            if ip + slen[s] > len(payload):
                corrupt("truncated segment payload")
            streams.append(payload[ip:ip + slen[s]])
            ip += slen[s]
        spos = [0] * STREAMS
        bitidx = 0
        seg_end = pos + seg_out_len
        if seg_end > out_len:
            corrupt("segment length overrun")

        def dec_bit(tab, idx):
            nonlocal bitidx
            p = tab[idx]
            s = bitidx & (STREAMS - 1)
            bitidx += 1
            x = states[s]
            slot = x & 4095
            bit = 1 if slot >= 4096 - p else 0
            f = p if bit else 4096 - p
            x = f * (x >> 12) + (slot - (4096 - p if bit else 0))
            while x < RANS_L:
                byte = streams[s][spos[s]] if spos[s] < slen[s] else 0
                spos[s] += 1
                x = (x << 8) | byte
            states[s] = x
            np_ = p + (((bit << 12) - p) >> 5)
            tab[idx] = 32 if np_ < 32 else (4064 if np_ > 4064 else np_)
            return bit

        def dec_raw():
            nonlocal bitidx
            s = bitidx & (STREAMS - 1)
            bitidx += 1
            x = states[s]
            slot = x & 4095
            bit = 1 if slot >= 2048 else 0
            x = 2048 * (x >> 12) + (slot - (2048 if bit else 0))
            while x < RANS_L:
                byte = streams[s][spos[s]] if spos[s] < slen[s] else 0
                spos[s] += 1
                x = (x << 8) | byte
            states[s] = x
            return bit

        def tree(tab, base, bits):
            node = 1
            for _ in range(bits):
                node = (node << 1) | dec_bit(tab, base + node)
            return node - (1 << bits)

        def length():
            if not dec_bit(m.len3, 0):
                return tree(m.len3, 32, 3) + 2
            if not dec_bit(m.len3, 16):
                return tree(m.len3, 160, 3) + 10
            slot = tree(m.len3, 288, 4)
            rem = 0
            for i in range(slot - 1, -1, -1):
                rem = (rem << 1) | dec_bit(m.len3, 544 + slot * 16 + i)
            return 18 + (1 << slot) - 1 + rem

        def offset(length_):
            slot = tree(m.off3, _len_class(length_) * 128, 6)
            if slot < 4:
                return slot + 1
            nbits = (slot >> 1) - 1
            base = (2 | (slot & 1)) << nbits
            if slot >= 14:
                high = 0
                for _ in range(nbits - 1, 3, -1):
                    high = (high << 1) | dec_raw()
                node = 1
                low = 0
                for i in range(4):
                    bit = dec_bit(m.off3, 4096 + node)
                    node = (node << 1) | bit
                    low |= bit << i
                return base + (high << 4) + low + 1
            val = 0
            for i in range(nbits - 1, -1, -1):
                val = (val << 1) | dec_bit(m.off3, 2048 + slot * 16 + i)
            return base + val + 1

        while pos < seg_end:
            ps = pos & 3
            fctx = ((m.state3 * 4 + ps) << 4) | (m.prevb[0] >> 4)
            if not dec_bit(m.flag3, fctx):
                expected = out[pos - m.reps[0]] \
                    if 0 < m.reps[0] <= pos else -1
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
                    bit = dec_bit(m.lit4, idx)
                    if matched and not mismatch and bit != match_bit:
                        mismatch = True
                    node = (node << 1) | bit
                    byte = (byte << 1) | bit
                out.append(byte)
                m.prevb[0] = byte
                pos += 1
                m.state3 = 0
                m.prev_match = 0
                continue
            is_rep = dec_bit(m.flag3, 256 + m.state3 * 4 + ps)
            if is_rep:
                rep = tree(m.flag3, 288 + ps * 8, 2)
                if m.reps[rep] <= 0:
                    corrupt("bad rep offset")
                off = m.reps[rep]
                len_ = length()
                m.reps = [off] + m.reps[:rep] + m.reps[rep + 1:]
                m.state3 = 2
            else:
                len_ = length()
                off = offset(len_)
                if off <= 0 or off > pos or off > WINDOW:
                    corrupt("bad offset")
                m.reps = [off] + m.reps[:3]
                m.state3 = 1
            if len_ < 2 or len_ > MAX_MATCH or pos + len_ > out_len:
                corrupt("bad match length")
            for _ in range(len_):
                out.append(out[pos - off])
                pos += 1
            m.prevb[0] = out[pos - 1]
            m.prev_match = 1
            if bitidx > nbits + 16:
                corrupt("bit count overrun")
        if bitidx != nbits:
            corrupt("bit count mismatch")
    if pos != out_len:
        corrupt("length mismatch")
    return bytes(out)


# ---------------- native accelerator ----------------
def _native_v6():
    lib = _v2.native_lib()
    if lib is None or not hasattr(lib, "mxna_encode_block_v6"):
        return None
    lib.mxna_encode_block_v6.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_int]
    lib.mxna_encode_block_v6.restype = ctypes.c_int
    lib.mxna_decode_block_v6.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                         ctypes.c_char_p, ctypes.c_int]
    lib.mxna_decode_block_v6.restype = ctypes.c_int
    return lib


def native_status() -> dict:
    lib = _native_v6()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


_MODE_NUM = {"greedy": 0, "optimal": 1, "unified": 2}


def _encode_block_native(lib, data, mode):
    cap = len(data) + len(data) // 4 + 16384
    out = ctypes.create_string_buffer(cap)
    n = lib.mxna_encode_block_v6(data, len(data), out, cap, _MODE_NUM[mode])
    if n < 0 or (n == 0 and len(data) > 0):
        raise ValidationError(f"neural-arith v6 native encode failed ({n})")
    return out.raw[:n]


def _decode_block_native(lib, payload, out_len):
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block_v6(payload, len(payload), out, out_len)
    if r != 0:
        raise ValidationError(
            f"neural-arith v6 native decode failed ({r}; corrupt)")
    return out.raw[:out_len]


def encode_v6(data, mode="unified", parallel=False, workers=4,
              force_reference=False):
    if mode not in MODES:
        raise ValidationError(f"neural-arith v6 mode must be one of {MODES}")
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v6 input cap {MAX_INPUT_BYTES} exceeded")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES]
              for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else _native_v6()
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
    out += struct.pack(">B", 6)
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


def decode_v6(stream, params=None, force_reference=False):
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError(
            "neural-arith v6: bad magic (corrupt or wrong codec)")
    if stream[4] != 6:
        raise ValidationError(
            f"neural-arith v6: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v6: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or \
            n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v6: corrupt block framing")
    pos = 53
    lib = None if force_reference else _native_v6()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v6: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v6: corrupt block lengths")
        payload = stream[pos:pos + plen]
        pos += plen
        if blen == 0:
            continue
        if lib is not None:
            out += _decode_block_native(lib, payload, blen)
        else:
            out += _decode_block_py(payload, blen)
    if len(out) != total_len:
        raise ValidationError("neural-arith v6: length mismatch (corrupt)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith v6: SHA-256 mismatch (corrupt; refused)")
    return bytes(out)
