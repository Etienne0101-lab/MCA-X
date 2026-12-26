"""Neural arithmetic coding — real, exact-lossless, archival-only.

A PAQ-style neural context-mixing probability model driving a binary
arithmetic (range) coder, implemented in pure Python stdlib:

- Adaptive bit-context counters (orders 0/1/2 over previous bytes +
  current-byte bit prefix) produce three probability estimates.
- A small online-trained MLP (input = context-estimate logits + hashed
  context embedding; one tanh hidden layer) mixes them into the final
  bit probability. Weights update by SGD after every bit, identically
  in encoder and decoder, so no model needs to be stored or shipped:
  the decoder replays the same learning trajectory from the pinned
  seed/architecture/hyperparameters recorded in the codec metadata.
- The arithmetic coder is exact: Decode(Encode(x)) == x, verified by
  SHA-256 in the stream header. Corruption is detected, never silently
  mis-decoded.

Determinism: pure-Python IEEE-754 double arithmetic in a fixed order,
probabilities quantized to 12-bit integers before entering the coder.
No numpy (BLAS reduction order is not part of the format). Pinned:
seed, hidden size, embedding size, learning-rate schedule, context
orders — all recorded in params; a decoder refuses mismatched pins.

Honest profile: this is a small online model, not an LLM compressor
(LMCompress/FineZip class). It is registered as an experimental-archival
codec, is never selected by any deployment profile, and is never in the
active memory pathway. Measured ratio/speed vs lzma/zstd are in
docs/BENCHMARKS.md — it is slower, and on most corpora worse. Its value
is a working, exact, self-contained neural-coding path whose lifecycle
cost is measured rather than asserted.

Guardrails: input cap (default 256 KiB per object, chunked into
independent 32 KiB streams) so archival encoding cannot hang production;
callers needing larger objects chunk at the MXMF object layer.
"""
from __future__ import annotations
import hashlib, math, random, struct, time

from ..util import ValidationError

MAGIC = b"MXNA"
FORMAT_VERSION = 1
MAX_INPUT_BYTES = 256 * 1024
CHUNK_BYTES = 32 * 1024
PINNED = {
    "seed": 20261225,
    "hidden": 8,
    "embed_dim": 6,
    "embed_buckets": 256,
    "lr0": 0.08,
    "lr_decay": 0.99995,
    "prob_bits": 12,
    "context_orders": [0, 1, 2],
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 500 else 1.0
    e = math.exp(x)
    return e / (1.0 + e)


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


class _NeuralBitModel:
    """Online MLP context mixer. Encoder and decoder run identical code."""

    def __init__(self, pinned=None):
        pin = dict(PINNED)
        if pinned:
            for k, v in pinned.items():
                if k in pin and pin[k] != v:
                    raise ValidationError(
                        f"neural-arith pinned parameter mismatch: {k} "
                        f"{v!r} != {pin[k]!r} (decoder refuses)")
        self.pin = pin
        rng = random.Random(pin["seed"])
        h, d, buckets = pin["hidden"], pin["embed_dim"], pin["embed_buckets"]
        # inputs: 3 context logits + bias + embedding sum (d)
        self.n_in = 4 + d
        self.embed = [[rng.uniform(-0.05, 0.05) for _ in range(d)]
                      for _ in range(buckets)]
        self.w1 = [[rng.uniform(-0.3, 0.3) for _ in range(self.n_in)]
                   for _ in range(h)]
        self.b1 = [0.0] * h
        self.w2 = [rng.uniform(-0.3, 0.3) for _ in range(h)]
        self.b2 = 0.0
        self.lr = pin["lr0"]
        # adaptive bit counters: key -> [count0, count1] (float, decayed)
        self.counters: dict = {}
        self.prev2 = 0
        self.prev1 = 0
        self.steps = 0

    def _context_probs(self, prefix: int, nbits: int):
        """Adaptive estimates from order-0/1/2 bit contexts."""
        keys = (
            (0, prefix, nbits),
            (1, self.prev1, prefix, nbits),
            (2, self.prev2, self.prev1, prefix, nbits),
        )
        probs = []
        for key in keys:
            c = self.counters.get(key)
            if c is None:
                probs.append(0.5)
            else:
                probs.append((c[1] + 0.5) / (c[0] + c[1] + 1.0))
        return keys, probs

    def predict(self, prefix: int, nbits: int):
        """Return (quantized P(bit=1) in 1..2^prob_bits-1, cache)."""
        keys, probs = self._context_probs(prefix, nbits)
        bucket = (self.prev1 * 31 + self.prev2 * 7 + prefix * 3 + nbits) \
            % self.pin["embed_buckets"]
        emb = self.embed[bucket]
        x = [_logit(probs[0]), _logit(probs[1]), _logit(probs[2]), 1.0] \
            + list(emb)
        hidden = []
        for j in range(self.pin["hidden"]):
            s = self.b1[j]
            row = self.w1[j]
            for i in range(self.n_in):
                s += row[i] * x[i]
            hidden.append(math.tanh(s))
        logit = self.b2
        for j in range(self.pin["hidden"]):
            logit += self.w2[j] * hidden[j]
        p = _sigmoid(logit)
        total = 1 << self.pin["prob_bits"]
        q = int(round(p * total))
        q = max(1, min(total - 1, q))
        return q, (keys, x, hidden, p, bucket)

    def update(self, bit: int, cache):
        keys, x, hidden, p, bucket = cache
        # adaptive counters with mild decay (bounded memory of old data)
        for key in keys:
            c = self.counters.get(key)
            if c is None:
                c = [0.0, 0.0]
                self.counters[key] = c
            c[bit] += 1.0
            if c[0] + c[1] > 64.0:
                c[0] *= 0.5
                c[1] *= 0.5
        # SGD on cross-entropy, identical trajectory both sides
        grad_logit = p - bit
        lr = self.lr
        grad_hidden = [0.0] * self.pin["hidden"]
        for j in range(self.pin["hidden"]):
            grad_hidden[j] = grad_logit * self.w2[j] * (1.0 - hidden[j] ** 2)
            self.w2[j] -= lr * grad_logit * hidden[j]
        self.b2 -= lr * grad_logit
        grad_x = [0.0] * self.n_in
        for j in range(self.pin["hidden"]):
            row = self.w1[j]
            g = grad_hidden[j]
            for i in range(self.n_in):
                grad_x[i] += g * row[i]
                row[i] -= lr * g * x[i]
            self.b1[j] -= lr * g
        emb = self.embed[bucket]
        for i in range(self.pin["embed_dim"]):
            emb[i] -= lr * grad_x[4 + i]
        self.lr *= self.pin["lr_decay"]
        self.steps += 1

    def finish_byte(self, byte: int):
        self.prev2 = self.prev1
        self.prev1 = byte


class _RangeEncoder:
    """32-bit binary arithmetic encoder with E1/E2/E3 renormalization."""

    def __init__(self):
        self.low = 0
        self.high = 0xFFFFFFFF
        self.pending = 0
        self.out = bytearray()
        self._bit_buffer = 0
        self._bit_count = 0

    def _emit_bit(self, bit: int):
        self._bit_buffer = (self._bit_buffer << 1) | bit
        self._bit_count += 1
        if self._bit_count == 8:
            self.out.append(self._bit_buffer)
            self._bit_buffer = 0
            self._bit_count = 0

    def _emit_with_pending(self, bit: int):
        self._emit_bit(bit)
        for _ in range(self.pending):
            self._emit_bit(1 - bit)
        self.pending = 0

    def encode_bit(self, bit: int, prob_one_q: int, prob_bits: int):
        total = 1 << prob_bits
        range_ = self.high - self.low + 1
        # split: [low, split) = bit 0, [split, high] = bit 1
        split = self.low + (range_ * (total - prob_one_q)) // total
        if bit:
            self.low = split
        else:
            self.high = split - 1
        while True:
            if self.high < 0x80000000:
                self._emit_with_pending(0)
            elif self.low >= 0x80000000:
                self._emit_with_pending(1)
                self.low -= 0x80000000
                self.high -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.pending += 1
                self.low -= 0x40000000
                self.high -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF

    def finish(self) -> bytes:
        self.pending += 1
        if self.low < 0x40000000:
            self._emit_with_pending(0)
        else:
            self._emit_with_pending(1)
        if self._bit_count:
            self.out.append(self._bit_buffer << (8 - self._bit_count))
            self._bit_buffer = 0
            self._bit_count = 0
        return bytes(self.out)


class _RangeDecoder:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0  # bit position
        self.low = 0
        self.high = 0xFFFFFFFF
        self.code = 0
        for _ in range(32):
            self.code = ((self.code << 1) | self._next_bit()) & 0xFFFFFFFF

    def _next_bit(self) -> int:
        byte_idx = self.pos // 8
        if byte_idx >= len(self.data):
            self.pos += 1
            return 0
        bit = (self.data[byte_idx] >> (7 - (self.pos % 8))) & 1
        self.pos += 1
        return bit

    def decode_bit(self, prob_one_q: int, prob_bits: int) -> int:
        total = 1 << prob_bits
        range_ = self.high - self.low + 1
        split = self.low + (range_ * (total - prob_one_q)) // total
        if self.code >= split:
            bit = 1
            self.low = split
        else:
            bit = 0
            self.high = split - 1
        while True:
            if self.high < 0x80000000:
                pass
            elif self.low >= 0x80000000:
                self.low -= 0x80000000
                self.high -= 0x80000000
                self.code -= 0x80000000
            elif self.low >= 0x40000000 and self.high < 0xC0000000:
                self.low -= 0x40000000
                self.high -= 0x40000000
                self.code -= 0x40000000
            else:
                break
            self.low = (self.low << 1) & 0xFFFFFFFF
            self.high = ((self.high << 1) | 1) & 0xFFFFFFFF
            self.code = ((self.code << 1) | self._next_bit()) & 0xFFFFFFFF
        return bit


def _encode_chunk(data: bytes) -> bytes:
    model = _NeuralBitModel()
    enc = _RangeEncoder()
    prob_bits = PINNED["prob_bits"]
    for byte in data:
        prefix = 0
        for nbits in range(8):
            bit = (byte >> (7 - nbits)) & 1
            q, cache = model.predict(prefix, nbits)
            enc.encode_bit(bit, q, prob_bits)
            model.update(bit, cache)
            prefix = (prefix << 1) | bit
        model.finish_byte(byte)
    return enc.finish()


def _decode_chunk(payload: bytes, length: int) -> bytes:
    model = _NeuralBitModel()
    dec = _RangeDecoder(payload)
    prob_bits = PINNED["prob_bits"]
    out = bytearray()
    for _ in range(length):
        prefix = 0
        byte = 0
        for nbits in range(8):
            q, cache = model.predict(prefix, nbits)
            bit = dec.decode_bit(q, prob_bits)
            model.update(bit, cache)
            prefix = (prefix << 1) | bit
            byte = (byte << 1) | bit
        model.finish_byte(byte)
        out.append(byte)
    return bytes(out)


def encode(data: bytes, max_input: int = MAX_INPUT_BYTES):
    """Encode -> (stream_bytes, params). Exact lossless."""
    if len(data) > max_input:
        raise ValidationError(
            f"neural-arith input cap {max_input} bytes exceeded "
            f"({len(data)}); chunk at the MXMF object layer — archival "
            "neural coding must never hang the active pathway")
    started = time.perf_counter()
    chunks = [data[i:i + CHUNK_BYTES]
              for i in range(0, len(data), CHUNK_BYTES)] or [b""]
    out = bytearray()
    out += MAGIC
    out += struct.pack(">B", FORMAT_VERSION)
    out += struct.pack(">Q", len(data))
    out += hashlib.sha256(data).digest()
    out += struct.pack(">I", len(chunks))
    for chunk in chunks:
        payload = _encode_chunk(chunk) if chunk else b""
        out += struct.pack(">I", len(chunk))
        out += struct.pack(">I", len(payload))
        out += payload
    params = dict(PINNED)
    params.update({"format_version": FORMAT_VERSION,
                   "chunk_bytes": CHUNK_BYTES, "chunks": len(chunks),
                   "encode_seconds": round(time.perf_counter() - started, 4)})
    return bytes(out), params


def decode(stream: bytes, params=None) -> bytes:
    """Decode + verify SHA-256. Corruption raises, never mis-decodes."""
    if params:
        _NeuralBitModel({k: params[k] for k in PINNED if k in params})
    header = 4 + 1 + 8 + 32 + 4
    if len(stream) < header or stream[:4] != MAGIC:
        raise ValidationError("neural-arith: bad magic (corrupt or wrong codec)")
    version = stream[4]
    if version != FORMAT_VERSION:
        raise ValidationError(
            f"neural-arith format version {version} unsupported "
            f"(this decoder: {FORMAT_VERSION})")
    total_len = struct.unpack(">Q", stream[5:13])[0]
    if total_len > MAX_INPUT_BYTES:
        raise ValidationError("neural-arith: declared length over cap")
    digest = stream[13:45]
    n_chunks = struct.unpack(">I", stream[45:49])[0]
    pos = 49
    out = bytearray()
    for _ in range(n_chunks):
        if pos + 8 > len(stream):
            raise ValidationError("neural-arith: truncated chunk header")
        chunk_len, payload_len = struct.unpack(">II", stream[pos:pos + 8])
        pos += 8
        if chunk_len > CHUNK_BYTES or pos + payload_len > len(stream):
            raise ValidationError("neural-arith: corrupt chunk lengths")
        payload = stream[pos:pos + payload_len]
        pos += payload_len
        out += _decode_chunk(payload, chunk_len) if chunk_len else b""
    if len(out) != total_len:
        raise ValidationError("neural-arith: length mismatch (corrupt stream)")
    if hashlib.sha256(bytes(out)).digest() != digest:
        raise ValidationError(
            "neural-arith: SHA-256 mismatch (corrupt stream; refused)")
    return bytes(out)
