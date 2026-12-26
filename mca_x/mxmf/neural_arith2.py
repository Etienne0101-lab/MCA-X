"""Neural arithmetic coding v2 — integer context-mixing + LZ hybrid.

Bit-exact pure-Python reference for the native C accelerator in
mca_x/mxmf/native/mxna.c. Integer-only model (no floats): PAQ-style
logistic context mixing over multi-order hashed contexts with
stretch/squash LUTs, online integer weight updates, APM refinement,
hash-chain LZ matches with repeat offsets, carry-less binary range
coder. See docs/NEURAL_CODEC_RESEARCH.md for design evidence.

The native accelerator produces/consumes IDENTICAL bytes; when it is
absent this reference is used automatically (much slower, same format).
v1 streams remain decodable via neural_arith.decode.
"""
from __future__ import annotations
import ctypes
import hashlib
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor

from ..util import ValidationError

MAGIC = b"MXNA"
FORMAT_VERSION = 2
BLOCK_BYTES = 1024 * 1024
MAX_INPUT_BYTES = 16 * 1024 * 1024
PINNED = {
    "format_version": 2,
    "model": "int-context-mix-lz-v2",
    "contexts": ["o0", "o1", "o2", "o3", "o4", "o6sparse", "word", "sparse"],
    "table_sizes": [256, 65536, 1 << 17, 1 << 18, 1 << 19, 1 << 19, 1 << 17, 1 << 17],
    "mixer_inputs": 10,
    "prob_bits": 12,
    "chain_tries": 256,
    "window": 1 << 20,
    "max_match": 1024,
    "block_bytes": BLOCK_BYTES,
}
_NIN = 10
_NTAB = 8
_TSIZE = PINNED["table_sizes"]
_HBITS = 17
_HSIZE = 1 << _HBITS
_MAX_MATCH = 1024
_WINDOW = 1 << 20
_CHAIN_TRIES = 256
_SQUASH_T = [1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,2047,
             2549,2994,3348,3607,3785,3901,3975,4022,4050,4068,4079,4085,4089,4092,4093,4094]


def _squash(d):
    if d > 2047:
        return 4095
    if d < -2047:
        return 0
    w = d & 127
    i = (d >> 7) + 16
    return (_SQUASH_T[i] * (128 - w) + _SQUASH_T[i + 1] * w + 64) >> 7


def _build_stretch():
    tbl = [2047] * 4096
    pi = 0
    for x in range(-2047, 2048):
        p = _squash(x)
        while pi <= p and pi < 4096:
            tbl[pi] = x
            pi += 1
    return tbl


_STRETCH = _build_stretch()


def _h32(x):
    x &= 0xFFFFFFFF
    x = (x * 0x9E3779B1) & 0xFFFFFFFF
    x ^= x >> 13
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 16
    return x


def _clamp12(p):
    return 1 if p < 1 else (4095 if p > 4095 else p)


class _RCEnc:
    def __init__(self):
        self.low = 0
        self.range = 0xFFFFFFFF
        self.out = bytearray()
        self.cache = 0
        self.cache_size = 1

    def _shift_low(self):
        if self.low < 0xFF000000 or (self.low >> 32):
            carry = 1 if (self.low >> 32) else 0
            while True:
                self.out.append((self.cache + carry) & 0xFF)
                self.cache = 0xFF
                self.cache_size -= 1
                if self.cache_size == 0:
                    break
            self.cache = (self.low >> 24) & 0xFF
        self.cache_size += 1
        self.low = (self.low << 8) & 0xFFFFFFFF

    def encode(self, bit, p1):
        bound = (self.range >> 12) * (4096 - p1)
        if bit:
            self.low += bound
            self.range -= bound
        else:
            self.range = bound
        while self.range < (1 << 24):
            self.range = (self.range << 8) & 0xFFFFFFFF
            self._shift_low()

    def flush(self):
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class _RCDec:
    def __init__(self, data):
        self.data = data
        self.pos = 0
        self.range = 0xFFFFFFFF
        self.code = 0
        for _ in range(5):
            self.code = ((self.code << 8) | self._next()) & 0xFFFFFFFF

    def _next(self):
        b = self.data[self.pos] if self.pos < len(self.data) else 0
        self.pos += 1
        return b

    def decode(self, p1):
        bound = (self.range >> 12) * (4096 - p1)
        if self.code >= bound:
            bit = 1
            self.code -= bound
            self.range -= bound
        else:
            bit = 0
            self.range = bound
        while self.range < (1 << 24):
            self.range = (self.range << 8) & 0xFFFFFFFF
            self.code = ((self.code << 8) | self._next()) & 0xFFFFFFFF
        return bit


class _Model:
    def __init__(self):
        self.tab = [[2048] * s for s in _TSIZE]
        self.W = [[(1 << 16) // _NIN] * _NIN for _ in range(512)]
        self.apm = [[j * 64 + 32 for j in range(64)] for _ in range(64)]
        self.apm2 = [[j * 64 + 32 for j in range(64)] for _ in range(16)]
        self.flagtab = [2048] * 8192
        self.lentab = [2048] * 512
        self.offtab = [2048] * 2048
        self.prevb = [0] * 8
        self.wordh = 0
        self.reps = [0, 0, 0, 0]
        self.prev_match = 0

    def advance(self, byte):
        if (97 <= byte <= 122) or (65 <= byte <= 90):
            self.wordh = (self.wordh * 31 + (byte | 32)) & 0xFFFFFFFF
        elif byte in (32, 10):
            self.wordh = 0
        self.prevb = [byte] + self.prevb[:7]


class _Coder:
    def __init__(self, enc=None, dec=None):
        self.m = _Model()
        self.enc = enc
        self.dec = dec

    def adaptive(self, tab, idx, bit_in=0, rate=4):
        p = _clamp12(tab[idx] & 4095)
        if self.enc is not None:
            bit = bit_in
            self.enc.encode(bit, p)
        else:
            bit = self.dec.decode(p)
        e = tab[idx]
        pp, cnt = e & 4095, e >> 12
        np_ = _clamp12(pp + (((bit << 12) - pp) >> rate))
        if cnt < 15:
            cnt += 1
        tab[idx] = (cnt << 12) | np_
        return bit

    def value(self, tab, base, v_in=0):
        slot = 0
        if self.enc is not None:
            while (1 << (slot + 1)) <= v_in + 1:
                slot += 1
        s = 0
        while self.adaptive(tab, base + s, 1 if (self.enc is not None and s < slot) else 0):
            s += 1
        slot = s
        rem = 0
        for i in range(slot - 1, -1, -1):
            b_in = ((v_in + 1 - (1 << slot)) >> i) & 1 if self.enc is not None else 0
            rem = (rem << 1) | self.adaptive(tab, base + 32 + slot * 4 + i, b_in)
        return (1 << slot) - 1 + rem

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
            st[_NTAB + 1] = 0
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
            m.apm[pb[0] >> 2][bucket] = _clamp12(
                m.apm[pb[0] >> 2][bucket] + (((bit << 12) - p1) >> 6))
            m.apm2[(pb[0] >> 4) & 15][p1 >> 6] = _clamp12(
                m.apm2[(pb[0] >> 4) & 15][p1 >> 6] + (((bit << 12) - p) >> 6))
            errm = (bit << 12) - pmix
            for i in range(_NIN):
                w[i] += (st[i] * errm) >> 15
            for i in range(_NTAB):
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


def _match_len(buf, cand, pos, maxlen):
    l = 0
    while l < maxlen and buf[cand + l] == buf[pos + l]:
        l += 1
    return l


def _offset_cost(off):
    s = 0
    while (1 << (s + 1)) <= off:
        s += 1
    return 2 * s + 2


def _encode_block_py(data: bytes) -> bytes:
    enc = _RCEnc()
    c = _Coder(enc=enc)
    m = c.m
    n = len(data)
    head = [-1] * _HSIZE
    chain = [-1] * max(1, n)

    def hash4(pos):
        return _h32(struct.unpack_from("<I", data, pos)[0]) & (_HSIZE - 1)

    def insert(pos):
        if pos + 4 <= n:
            h = hash4(pos)
            chain[pos] = head[h]
            head[h] = pos

    pos = 0
    while pos < n:
        maxlen = min(n - pos, _MAX_MATCH)
        best_len, best_off, best_rep, best_score = 0, 0, -1, -1000000
        for r in range(4):
            off = m.reps[r]
            if 0 < off <= pos:
                l = _match_len(data, pos - off, pos, maxlen)
                if l >= 2:
                    score = l * 8 - (r * 2 + 3)
                    if score > best_score:
                        best_score, best_len, best_off, best_rep = score, l, off, r
        if pos + 4 <= n:
            cand = head[hash4(pos)]
            tries = 0
            while cand >= 0 and tries < _CHAIN_TRIES and pos - cand <= _WINDOW:
                if best_len >= maxlen:
                    break
                if data[cand + best_len] == data[pos + best_len] or best_len < 4:
                    l = _match_len(data, cand, pos, maxlen)
                    if l >= 4:
                        off = pos - cand
                        score = l * 8 - _offset_cost(off)
                        if score > best_score:
                            best_score, best_len, best_off, best_rep = score, l, off, -1
                cand = chain[cand]
                tries += 1
        use_match = (best_len >= 5 or (best_len >= 4 and best_score >= 18)
                     or (best_rep >= 0 and best_len >= 2))
        if use_match and best_len < maxlen and pos + 1 < n:
            nl = 0
            for r in range(4):
                off = m.reps[r]
                if 0 < off <= pos + 1:
                    nl = max(nl, _match_len(data, pos + 1 - off, pos + 1, maxlen - 1))
            if pos + 5 <= n:
                cand = head[hash4(pos + 1)]
                tries = 0
                while cand >= 0 and tries < 8 and pos + 1 - cand <= _WINDOW:
                    nl = max(nl, _match_len(data, cand, pos + 1, maxlen - 1))
                    cand = chain[cand]
                    tries += 1
            if nl > best_len + 1:
                use_match = False
        fctx = ((m.prevb[0] & 0xF0) << 4) | (m.prev_match << 3) | (pos & 7)
        c.adaptive(m.flagtab, fctx, 1 if use_match else 0)
        if use_match:
            is_rep = best_rep >= 0
            c.adaptive(m.flagtab, 4096 + m.prev_match, 1 if is_rep else 0)
            if is_rep:
                c.adaptive(m.flagtab, 4100, 1 if best_rep >= 2 else 0)
                if best_rep >= 2:
                    c.adaptive(m.flagtab, 4101, 1 if best_rep == 3 else 0)
                else:
                    c.adaptive(m.flagtab, 4102, 1 if best_rep == 1 else 0)
                off = m.reps[best_rep]
                m.reps = [off] + m.reps[:best_rep] + m.reps[best_rep + 1:]
            else:
                c.value(m.offtab, 0, best_off - 1)
                m.reps = [best_off] + m.reps[:3]
            c.value(m.lentab, 0, best_len - 2)
            for _ in range(best_len):
                insert(pos)
                m.advance(data[pos])
                pos += 1
            m.prev_match = 1
        else:
            expected = data[pos - m.reps[0]] if 0 < m.reps[0] <= pos else -1
            c.literal(data[pos], expected)
            insert(pos)
            m.advance(data[pos])
            pos += 1
            m.prev_match = 0
    return enc.flush()


def _decode_block_py(payload: bytes, out_len: int) -> bytes:
    dec = _RCDec(payload)
    c = _Coder(dec=dec)
    m = c.m
    out = bytearray()
    pos = 0
    while pos < out_len:
        fctx = ((m.prevb[0] & 0xF0) << 4) | (m.prev_match << 3) | (pos & 7)
        if c.adaptive(m.flagtab, fctx):
            is_rep = c.adaptive(m.flagtab, 4096 + m.prev_match)
            if is_rep:
                if c.adaptive(m.flagtab, 4100):
                    rep = 3 if c.adaptive(m.flagtab, 4101) else 2
                else:
                    rep = 1 if c.adaptive(m.flagtab, 4102) else 0
                if m.reps[rep] <= 0:
                    raise ValidationError("neural-arith v2: bad rep offset (corrupt)")
                off = m.reps[rep]
                m.reps = [off] + m.reps[:rep] + m.reps[rep + 1:]
            else:
                off = c.value(m.offtab, 0) + 1
                if off > pos or off > _WINDOW:
                    raise ValidationError("neural-arith v2: bad offset (corrupt)")
                m.reps = [off] + m.reps[:3]
            length = c.value(m.lentab, 0) + 2
            if length < 2 or length > _MAX_MATCH or pos + length > out_len:
                raise ValidationError("neural-arith v2: bad match length (corrupt)")
            for _ in range(length):
                b = out[pos - off]
                out.append(b)
                m.advance(b)
                pos += 1
            m.prev_match = 1
        else:
            expected = out[pos - m.reps[0]] if 0 < m.reps[0] <= pos else -1
            b = c.literal(0, expected)
            out.append(b)
            m.advance(b)
            pos += 1
            m.prev_match = 0
    return bytes(out)


# ---------------- native accelerator ----------------
_native = None
_native_tried = False


def _native_candidates():
    env = os.environ.get("MCA_X_NATIVE_LIB")
    if env:
        yield env
    here = os.path.dirname(os.path.abspath(__file__))
    yield os.path.join(here, "native", "_mxna.so")
    yield os.path.join(here, "native", "libmxna.so")
    yield os.path.join(os.getcwd(), "build", "_mxna.so")


def native_lib():
    global _native, _native_tried
    if _native_tried:
        return _native
    _native_tried = True
    for path in _native_candidates():
        if path and os.path.exists(path):
            try:
                lib = ctypes.CDLL(path)
                lib.mxna_encode_block.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                                  ctypes.c_char_p, ctypes.c_int]
                lib.mxna_encode_block.restype = ctypes.c_int
                lib.mxna_decode_block.argtypes = [ctypes.c_char_p, ctypes.c_int,
                                                  ctypes.c_char_p, ctypes.c_int]
                lib.mxna_decode_block.restype = ctypes.c_int
                lib.mxna_version.restype = ctypes.c_char_p
                _native = lib
                return lib
            except OSError:
                continue
    return None


def native_status() -> dict:
    lib = native_lib()
    return {"available": lib is not None,
            "version": lib.mxna_version().decode() if lib else None,
            "fallback": "pure-Python reference (identical bytes, slower)"}


def _encode_block_native(lib, data: bytes) -> bytes:
    out = ctypes.create_string_buffer(len(data) + 1024)
    n = lib.mxna_encode_block(data, len(data), out, len(data) + 1024)
    if n <= 0:
        raise ValidationError(f"neural-arith v2 native encode failed ({n})")
    return out.raw[:n]


def _decode_block_native(lib, payload: bytes, out_len: int) -> bytes:
    out = ctypes.create_string_buffer(max(1, out_len))
    r = lib.mxna_decode_block(payload, len(payload), out, out_len)
    if r != 0:
        raise ValidationError(f"neural-arith v2 native decode failed ({r}; corrupt stream)")
    return out.raw[:out_len]


def encode_v2(data: bytes, parallel: bool = False, workers: int = 4,
              force_reference: bool = False):
    if len(data) > MAX_INPUT_BYTES:
        raise ValidationError(
            f"neural-arith v2 input cap {MAX_INPUT_BYTES} bytes exceeded ({len(data)})")
    started = time.perf_counter()
    blocks = [data[i:i + BLOCK_BYTES] for i in range(0, len(data), BLOCK_BYTES)] or [b""]
    lib = None if force_reference else native_lib()
    if lib is not None:
        if parallel and len(blocks) > 1:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
                payloads = list(ex.map(lambda b: _encode_block_native(lib, b), blocks))
        else:
            payloads = [_encode_block_native(lib, b) for b in blocks]
        engine = "native"
    else:
        payloads = [_encode_block_py(b) for b in blocks]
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
    params.update({"engine": engine, "parallel": bool(parallel and len(blocks) > 1),
                   "blocks": len(blocks),
                   "encode_seconds": round(time.perf_counter() - started, 4)})
    return bytes(out), params


def decode_v2(stream: bytes, params=None, force_reference: bool = False) -> bytes:
    header = 4 + 1 + 8 + 32 + 8
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError("neural-arith v2: bad magic (corrupt or wrong codec)")
    if stream[4] != FORMAT_VERSION:
        raise ValidationError(f"neural-arith v2: format version {stream[4]} unsupported")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith v2: declared length over cap")
    digest = stream[13:45]
    block_bytes, n_blocks = struct.unpack(">II", stream[45:53])
    if block_bytes != BLOCK_BYTES or n_blocks > (MAX_INPUT_BYTES // BLOCK_BYTES) + 1:
        raise ValidationError("neural-arith v2: corrupt block framing")
    pos = 53
    lib = None if force_reference else native_lib()
    out = bytearray()
    for _ in range(n_blocks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith v2: truncated block header")
        blen, plen = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if blen > BLOCK_BYTES or pos + plen > len(stream):
            raise ValidationError("neural-arith v2: corrupt block lengths")
        payload = stream[pos:pos + plen]
        pos += plen
        if blen == 0:
            continue
        out += (_decode_block_native(lib, payload, blen) if lib is not None
                else _decode_block_py(payload, blen))
    if len(out) != total_len:
        raise ValidationError("neural-arith v2: length mismatch (corrupt stream)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError("neural-arith v2: SHA-256 mismatch (corrupt stream; refused)")
    return bytes(out)
