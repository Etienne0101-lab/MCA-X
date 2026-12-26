"""MXMF codec registry + Compression/Codec Orchestrator (CCO).

Every codec declares name/version/licence/data types/lossiness/platforms/
hardware/complexity/reconstruction needs/limitations/compatibility.
Real codecs: identity, zlib, gzip, bz2, lzma (stdlib), structured-json
(columnar transform + lossless), delta (numeric byte streams), zstd
(optional `zstandard` extra or system `zstd` binary, capability-detected),
openzl (optional `openzl` extra, capability-detected — verified working
with the 0.3.0 wheel in a venv; absent = honest unavailable + fallback),
vector-quant (seeded random-rotation scalar quantization, TurboQuant-STYLE
research adapter — explicitly NOT official TurboQuant, which has no
official implementation; lossy, derivatives only).

Policy invariants (enforced, tested):
- exact-fidelity objects can NEVER be assigned a lossy codec;
- unknown data -> safe proven lossless fallback;
- no codec stacking unless a named benchmarked profile says so;
- historical objects keep codec name+version+params to decode forever.
"""
from __future__ import annotations
import bz2, gzip, hashlib, importlib.util, io, json, lzma, math, os, random
import shutil, struct, subprocess, zlib
from ..util import ValidationError, canonical_json

FIDELITIES = ("exact", "high", "balanced", "archival")
VECTOR_PROFILES = {  # bits/coordinate; full = float32 canonical
    "full": None, "high": 8, "balanced": 4, "density": 3, "archival": 2}


class CodecUnavailable(ValidationError):
    status = 503


def _zstd_module():
    return importlib.util.find_spec("zstandard") is not None


def _zstd_binary():
    return shutil.which("zstd")


def _openzl_available():
    return importlib.util.find_spec("openzl") is not None and \
        importlib.util.find_spec("numpy") is not None


# ---------------------------------------------------------------- codecs
class Codec:
    name = "base"; version = "1"; licence = "MIT (MCA-X)"; lossy = False
    data_types = ("bytes",); platforms = ("any",); hardware = "cpu"
    encode_complexity = "O(n)"; decode_complexity = "O(n)"
    reconstruction = "decoder only"; limitations = ""
    compatibility = "stable"

    def available(self): return True
    def available_explicit(self):
        """Explicit user request: may use slower reference paths
        that profile defaults must not silently select."""
        return self.available()
    def encode(self, data: bytes, params=None): return data, {}
    def decode(self, data: bytes, params=None): return data
    def describe(self):
        return {"name": self.name, "version": self.version,
                "licence": self.licence, "lossy": self.lossy,
                "data_types": list(self.data_types),
                "platforms": list(self.platforms), "hardware": self.hardware,
                "encode_complexity": self.encode_complexity,
                "decode_complexity": self.decode_complexity,
                "reconstruction_requirements": self.reconstruction,
                "limitations": self.limitations,
                "compatibility_status": self.compatibility,
                "available": self.available()}


class Identity(Codec):
    name = "identity"; limitations = "no compression; T0/T1 latency tier"


class Zlib(Codec):
    name = "zlib"; licence = "zlib licence (stdlib)"
    limitations = "general-purpose DEFLATE"
    def encode(self, data, params=None):
        level = int((params or {}).get("level", 6))
        return zlib.compress(data, level), {"level": level}
    def decode(self, data, params=None): return zlib.decompress(data)


class Gzip(Codec):
    name = "gzip"; licence = "zlib licence (stdlib)"
    limitations = "DEFLATE + gzip framing overhead vs zlib"
    def encode(self, data, params=None):
        level = int((params or {}).get("level", 6))
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=level,
                           mtime=0) as f:
            f.write(data)
        return buf.getvalue(), {"level": level}
    def decode(self, data, params=None): return gzip.decompress(data)


class Bz2(Codec):
    name = "bz2"; licence = "BSD-style (stdlib)"
    limitations = "slow encode; good ratio on text"
    def encode(self, data, params=None):
        level = int((params or {}).get("level", 9))
        return bz2.compress(data, level), {"level": level}
    def decode(self, data, params=None): return bz2.decompress(data)


class Lzma(Codec):
    name = "lzma"; licence = "public domain XZ (stdlib)"
    limitations = "slowest encode; best stdlib ratio; archival tier"
    def encode(self, data, params=None):
        preset = int((params or {}).get("preset", 6))
        return lzma.compress(data, preset=preset), {"preset": preset}
    def decode(self, data, params=None): return lzma.decompress(data)


class StructuredJson(Codec):
    """Columnar transform for canonical-JSON record collections + zlib.

    For a JSON list of flat objects (or single object): keys are stored
    once, values column-wise — repeated key names / enum values collapse
    before DEFLATE. Byte-exact: the transform is only used when canonical
    re-serialisation reproduces the input exactly; otherwise raw+zlib.
    This is the MCA-X-native structured profile benchmarked against plain
    codecs (OpenZL is the external format-aware alternative when present).
    """
    name = "structured-json"; data_types = ("structured_json", "bytes")
    limitations = "columnar path needs canonical JSON list/object of flat values"

    def encode(self, data, params=None):
        payload = None
        try:
            obj = json.loads(data)
            if isinstance(obj, dict):
                obj = [obj]; single = True
            else:
                single = False
            if isinstance(obj, list) and obj and all(
                    isinstance(r, dict) for r in obj):
                keys = sorted({k for r in obj for k in r})
                cols = [[r.get(k) for r in obj] for k in keys]
                present = [[k in r for k in keys] for r in obj]
                candidate = {"keys": keys, "cols": cols, "present": present,
                             "single": single}
                if self._reconstruct(candidate) == data:
                    payload = b"C" + zlib.compress(
                        canonical_json(candidate).encode(), 9)
        except Exception:
            payload = None
        if payload is None:
            payload = b"R" + zlib.compress(data, 9)
        return payload, {"transform": "columnar" if payload[:1] == b"C" else "raw"}

    @staticmethod
    def _reconstruct(c):
        rows = []
        for i, pres in enumerate(c["present"]):
            row = {k: c["cols"][j][i] for j, k in enumerate(c["keys"]) if pres[j]}
            rows.append(row)
        obj = rows[0] if c.get("single") else rows
        return canonical_json(obj).encode()

    def decode(self, data, params=None):
        if not data:
            raise ValidationError("structured-json: empty payload")
        tag, body = data[:1], zlib.decompress(data[1:])
        if tag == b"R":
            return body
        if tag == b"C":
            return self._reconstruct(json.loads(body))
        raise ValidationError(f"structured-json: bad tag {tag!r}")


class Delta(Codec):
    """Byte-delta transform + zlib for numeric/model byte streams."""
    name = "delta"; data_types = ("numeric_bytes", "bytes")
    limitations = "helps smooth numeric streams; can hurt random data (policy-gated)"
    def encode(self, data, params=None):
        if not data:
            return b"", {}
        out = bytearray(len(data)); prev = 0
        for i, b in enumerate(data):
            out[i] = (b - prev) & 0xFF; prev = b
        return zlib.compress(bytes(out), 9), {}
    def decode(self, data, params=None):
        if not data:
            return b""
        raw = zlib.decompress(data); out = bytearray(len(raw)); prev = 0
        for i, d in enumerate(raw):
            prev = (prev + d) & 0xFF; out[i] = prev
        return bytes(out)


class Zstd(Codec):
    name = "zstd"; licence = "BSD-3-Clause (Meta zstd)"
    limitations = "needs optional zstandard extra or system zstd binary"
    compatibility = "optional"
    def available(self): return _zstd_module() or bool(_zstd_binary())
    def encode(self, data, params=None):
        level = int((params or {}).get("level", 3))
        if _zstd_module():
            import zstandard
            return zstandard.ZstdCompressor(level=level).compress(data), \
                {"level": level, "backend": "python-zstandard"}
        exe = _zstd_binary()
        if not exe:
            raise CodecUnavailable("zstd unavailable: install mca-x[zstd] "
                                   "or system zstd")
        p = subprocess.run([exe, "-q", "-c", f"-{level}"], input=data,
                           capture_output=True, timeout=120)
        if p.returncode != 0:
            raise CodecUnavailable(f"zstd binary failed: {p.stderr[:200]!r}")
        return p.stdout, {"level": level, "backend": "system-zstd"}
    def decode(self, data, params=None):
        if _zstd_module():
            import zstandard
            return zstandard.ZstdDecompressor().decompress(
                data, max_output_size=1 << 31)
        exe = _zstd_binary()
        if not exe:
            raise CodecUnavailable("zstd decoder unavailable")
        p = subprocess.run([exe, "-q", "-d", "-c"], input=data,
                           capture_output=True, timeout=120)
        if p.returncode != 0:
            raise ValidationError(f"zstd decompress failed: {p.stderr[:200]!r}")
        return p.stdout


class OpenZL(Codec):
    """Real OpenZL adapter (Meta, BSD licence) when the optional wheel is
    installed. Verified locally with openzl 0.3.0 + numpy in a venv
    (structured JSON round-trip exact). Absent -> unavailable, policy
    falls back to structured-json/zstd/lzma; never faked."""
    name = "openzl"; version = "0.3.0"; licence = "BSD (Meta Platforms)"
    data_types = ("structured_json", "bytes", "numeric_bytes")
    limitations = "optional extra mca-x[openzl] (needs numpy); format-aware graphs"
    compatibility = "optional"
    def available(self): return _openzl_available()
    def _ctx(self):
        import numpy as np  # noqa
        from openzl import ext
        from openzl.ext import graphs
        comp = ext.Compressor()
        comp.set_parameter(ext.CParam.FormatVersion, ext.MAX_FORMAT_VERSION)
        comp.select_starting_graph(graphs.Compress()(comp))
        ctx = ext.CCtx(); ctx.ref_compressor(comp)
        ctx.set_parameter(ext.CParam.FormatVersion, ext.MAX_FORMAT_VERSION)
        return ext, ctx
    def encode(self, data, params=None):
        if not self.available():
            raise CodecUnavailable("openzl unavailable: pip install 'mca-x[openzl]'")
        import numpy as np
        ext, ctx = self._ctx()
        arr = np.frombuffer(data, dtype=np.uint8)
        return ctx.compress([ext.Input(ext.Type.Serial, arr)]), \
            {"format_version": ext.MAX_FORMAT_VERSION, "graph": "Compress"}
    def decode(self, data, params=None):
        if not self.available():
            raise CodecUnavailable("openzl decoder unavailable")
        from openzl import ext
        outs = ext.DCtx().decompress(data)
        return b"".join(o.content.as_bytes() for o in outs)


# ------------------------------------------------- vector quantization
from functools import lru_cache

@lru_cache(maxsize=16)
def _rotation(dim: int, seed: int):
    """Seeded random orthogonal matrix (Gram-Schmidt). Deterministic.
    Cached: recomputing per vector dominated benchmark time."""
    rng = random.Random(seed)
    cols = []
    for _ in range(dim):
        v = [rng.gauss(0, 1) for _ in range(dim)]
        for c in cols:
            d = sum(a * b for a, b in zip(v, c))
            v = [a - d * b for a, b in zip(v, c)]
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        cols.append([x / n for x in v])
    return cols  # columns


def quantize_vector(vec, bits: int, seed: int = 1234):
    """TurboQuant-STYLE: random rotation -> per-coordinate scalar quantize.
    Returns (packed_codes_bytes, params). NOT official TurboQuant."""
    dim = len(vec)
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    unit = [x / norm for x in vec]
    rot = _rotation(dim, seed)
    rotated = [sum(unit[i] * rot[j][i] for i in range(dim)) for j in range(dim)]
    # rotated coords of a unit vector concentrate ~ N(0, 1/dim); clip at 3.5 sigma
    sigma = 1.0 / math.sqrt(dim)
    lo, hi = -3.5 * sigma, 3.5 * sigma
    levels = (1 << bits) - 1
    codes = []
    for x in rotated:
        c = round((min(max(x, lo), hi) - lo) / (hi - lo) * levels)
        codes.append(c)
    # bit-pack codes
    packed = bytearray(); acc = 0; acc_bits = 0
    for c in codes:
        acc = (acc << bits) | c; acc_bits += bits
        while acc_bits >= 8:
            acc_bits -= 8
            packed.append((acc >> acc_bits) & 0xFF)
    if acc_bits:
        packed.append((acc << (8 - acc_bits)) & 0xFF)
    return bytes(packed), {"dim": dim, "bits": bits, "seed": seed,
                            "norm": norm, "clip_sigma": 3.5}


def dequantize_vector(packed: bytes, params: dict):
    dim, bits, seed = params["dim"], params["bits"], params.get("seed", 1234)
    norm = params.get("norm", 1.0)
    sigma = 1.0 / math.sqrt(dim)
    lo, hi = -3.5 * sigma, 3.5 * sigma
    levels = (1 << bits) - 1
    codes = []; acc = 0; acc_bits = 0; idx = 0
    while len(codes) < dim:
        while acc_bits < bits and idx < len(packed):
            acc = (acc << 8) | packed[idx]; idx += 1; acc_bits += 8
        acc_bits -= bits
        codes.append((acc >> acc_bits) & levels)
    rotated = [lo + (c / levels) * (hi - lo) for c in codes]
    rot = _rotation(dim, seed)
    unit = [sum(rotated[j] * rot[j][i] for j in range(dim)) for i in range(dim)]
    return [x * norm for x in unit]


class VectorQuant(Codec):
    name = "vector-quant"; lossy = True; data_types = ("vector_f32",)
    limitations = ("TurboQuant-STYLE research adapter (random rotation + "
                   "scalar quantization); NOT official TurboQuant (no "
                   "official implementation exists); derivatives only, "
                   "canonical vectors preserved")
    compatibility = "experimental"
    def encode(self, data, params=None):
        params = params or {}
        dim = int(params.get("dim") or (len(data) // 4))
        vec = list(struct.unpack(f"<{dim}f", data[:dim * 4]))
        bits = int(params.get("bits", 4))
        return quantize_vector(vec, bits, int(params.get("seed", 1234)))
    def decode(self, data, params=None):
        vec = dequantize_vector(data, params or {})
        return struct.pack(f"<{len(vec)}f", *vec)


class NeuralArith(Codec):
    """Neural arithmetic coding v9 unified (v0.11.0) + legacy modes.

    lzma preset 6 is the basement benchmark (Stephen directive):
    superiority gate = ratio >= lzma6+3%, encode >= 1.5x lzma6,
    decode >= 1.25x lzma6. ARCHIVAL promotion requires the
    superiority gate broadly, not mere parity.

    - unified (default, format v11): fused-ctx BWT (fused
      run/literal tokens, finer classes, factorized clustered
      tables in entropy-coded header, 14-bit rANS), ctx-BWT
      peak-ratio path (actual-size candidate below 64 KB),
      screened LZP+BWT and SA-candidate LZ paths, and a
      dictionary-primed LZ path when an immune-memory
      dictionary is supplied (dictionary id+version in segment
      header; missing or mismatched dictionary refused).
      Measured v0.15.0: encode 2.4-3.4x lzma6, SciFact ratio
      +3.21/+5.95/+8.79%, docs ratio +2.37% at 256 KB, decode
      medians around 1.25x at 256 KB (BENCHMARKS.md) --
      superiority gate not passed broadly cold, so ARCHIVAL
      stays lzma. Cyclic dictionary priming converges ~-9%
      cumulative stored bytes (fabric level).
    - bwt / lzp-bwt / lz / dict / ctx: v11 single-path modes
      (ctx = v10 ctx-BWT peak-ratio path).
    - unified-v10..., unified-v9..., unified-v8..., v7, v6,
      optimal/balanced/fast/decode-fast/accel: legacy modes.
    Native C accelerator with bit-exact pure-Python reference;
    v1-v10 streams decodable. Exact lossless (SHA-256)."""
    name = "neural-arith"; version = "11"
    data_types = ("text", "bytes")
    encode_complexity = ("O(n) SA-IS + BWT + clustering; unified "
                         "encode 2.4-3.4x lzma preset 6 speed "
                         "(measured v0.15.0)")
    decode_complexity = ("O(n); entropy-coded header + fused "
                         "token rANS + SIMD inverse MTF + "
                         "checkpoint-parallel inverse BWT "
                         "(measured BENCHMARKS.md v0.15.0)")
    reconstruction = "decoder + pinned integer model/grammar/block size"
    limitations = ("superiority gate vs lzma6 basement (ratio+3%, "
                   "encode 1.5x, decode 1.25x) not passed broadly "
                   "cold: docs ratio (+2.37% at 256 KB vs +3% "
                   "needed), decode medians around threshold "
                   "(measured gaps in BENCHMARKS.md v0.15.0); "
                   "8 KB inputs pay "
                   "segment overhead; input cap 16 MiB/object; "
                   "dictionary cap 256 KiB; pure-Python fallback "
                   "identical bytes but slow")
    compatibility = "experimental-archival"
    def available(self):
        # Deployment default requires native speed; pure-Python
        # reference remains for explicit force_reference use.
        try:
            from . import neural_arith11
            return neural_arith11.native_status()["available"]
        except Exception:
            return False
    def available_explicit(self):
        # Explicit request honoured via bit-exact pure-Python
        # reference when native accelerator absent (slow, exact);
        # profile defaults still require native (available()).
        return True
    MODES = ("unified", "bwt", "lzp-bwt", "lz", "dict", "ctx",
             "unified-v10", "bwt-v10", "lzp-bwt-v10", "lz-v10",
             "unified-v9", "bwt-v9", "lzp-bwt-v9", "lz-v9",
             "unified-v8", "bwt-v8", "lzp-bwt-v8", "lz-v8",
             "unified-v7", "bwt-v7", "lz-v7", "unified-v6",
             "optimal", "balanced", "fast", "decode-fast", "accel")
    def encode(self, data, params=None):
        from . import (neural_arith3, neural_arith4, neural_arith6,
                       neural_arith7, neural_arith8, neural_arith9,
                       neural_arith10, neural_arith11)
        p = params or {}
        mode = p.get("mode", "unified")
        kw = {"parallel": bool(p.get("parallel")),
              "workers": int(p.get("workers", 4)),
              "force_reference": bool(p.get("force_reference"))}
        if mode in ("unified", "bwt", "lzp-bwt", "lz", "dict", "ctx"):
            return neural_arith11.encode_v11(
                data, mode=mode,
                dictionary=p.get("_dictionary_bytes"),
                dictionary_version=int(p.get("dictionary_version", 0)),
                **kw)
        if mode in ("unified-v10", "bwt-v10", "lzp-bwt-v10", "lz-v10"):
            encoded, used = neural_arith10.encode_v10(
                data, mode=mode[:-4],
                dictionary=p.get("_dictionary_bytes"),
                dictionary_version=int(p.get("dictionary_version", 0)),
                **kw)
            return encoded, {**used, "mode": mode}
        if mode in ("unified-v9", "bwt-v9", "lzp-bwt-v9", "lz-v9"):
            encoded, used = neural_arith9.encode_v9(
                data, mode=mode[:-3],
                dictionary=p.get("_dictionary_bytes"),
                dictionary_version=int(p.get("dictionary_version", 0)),
                genes=p.get("genes"),
                inherit=bool(p.get("inherit", True)),
                select=bool(p.get("select", True)), **kw)
            return encoded, {**used, "mode": mode}
        if mode in ("unified-v8", "bwt-v8", "lzp-bwt-v8", "lz-v8"):
            encoded, used = neural_arith8.encode_v8(
                data, mode=mode[:-3], **kw)
            return encoded, {**used, "mode": mode}
        if mode in ("unified-v7", "bwt-v7", "lz-v7"):
            encoded, params = neural_arith7.encode_v7(
                data, mode=mode[:-3], **kw)
            return encoded, {**params, "mode": mode}
        if mode == "unified-v6":
            encoded, params = neural_arith6.encode_v6(
                data, mode="unified", **kw)
            return encoded, {**params, "mode": mode}
        if mode == "optimal":
            return neural_arith3.encode_v3(data, mode="optimal", **kw)
        if mode in ("balanced", "fast"):
            return neural_arith4.encode_v4(data, mode=mode, **kw)
        if mode in ("decode-fast", "accel"):
            return neural_arith4.encode_v5(data, mode=mode, **kw)
        raise ValidationError(
            f"neural-arith mode must be one of {self.MODES}")
    def decode(self, data, params=None):
        from . import (neural_arith, neural_arith2, neural_arith3,
                       neural_arith4, neural_arith6, neural_arith7,
                       neural_arith8, neural_arith9, neural_arith10,
                       neural_arith11)
        if len(data) > 4 and data[:4] == b"MXNA":
            if data[4] == 11:
                return neural_arith11.decode_v11(data, params)
            if data[4] == 10:
                return neural_arith10.decode_v10(data, params)
            if data[4] == 9:
                return neural_arith9.decode_v9(data, params)
            if data[4] == 8:
                return neural_arith8.decode_v8(data, params)
            if data[4] == 7:
                return neural_arith7.decode_v7(data, params)
            if data[4] == 6:
                return neural_arith6.decode_v6(data, params)
            if data[4] == 5:
                return neural_arith4.decode_v5(data, params)
            if data[4] == 4:
                return neural_arith4.decode_v4(data, params)
            if data[4] == 3:
                return neural_arith3.decode_v3(data, params)
            if data[4] == 2:
                return neural_arith2.decode_v2(data, params)
        return neural_arith.decode(data, params)  # v1 legacy


def neural_archival_gate(rows: list[dict]) -> dict:
    """Gate tiers vs the lzma6 basement benchmark.

    rows: benchmark dicts with codec/ratio/encode_ms/decode_ms at
    one size. Parity gate: ratio/encode/decode all >= lzma6.
    Superiority gate (Stephen directive, ARCHIVAL promotion
    requires this broadly): ratio >= lzma6+3%, encode >= 1.5x
    lzma6 MB/s, decode >= 1.25x lzma6 MB/s. `eligible` reflects
    superiority; parity is reported separately. Margins vs lzma6
    are explicit per mode."""
    by = {r["codec"]: r for r in rows}
    lz = by.get("lzma6")
    mode_rows = {name: by[name] for name in (
        "neural-arith-v11-unified", "neural-arith-v11-bwt",
        "neural-arith-v11-lzp-bwt", "neural-arith-v11-lz",
        "neural-arith-v11-ctx",
        "neural-arith-v10-unified", "neural-arith-v10-bwt",
        "neural-arith-v10-lzp-bwt", "neural-arith-v10-lz",
        "neural-arith-v9-unified", "neural-arith-v9-bwt",
        "neural-arith-v9-lzp-bwt", "neural-arith-v9-lz",
        "neural-arith-v8-unified", "neural-arith-v8-bwt",
        "neural-arith-v8-lzp-bwt", "neural-arith-v8-lz",
        "neural-arith-v7-unified", "neural-arith-v7-bwt",
        "neural-arith-v7-lz", "neural-arith-v6-unified",
        "neural-arith-v3-optimal", "neural-arith-v4-balanced",
        "neural-arith-v4-fast", "neural-arith-v5-decode-fast",
        "neural-arith-v5-accel") if name in by}
    if not lz or not mode_rows:
        return {"eligible": False, "parity_eligible": False,
                "superiority_eligible": False,
                "reason": "missing neural-arith/lzma6 rows"}
    modes = {}
    parity_eligible = False
    superiority_eligible = False
    for name, na in mode_rows.items():
        ratio_margin = na["ratio"] / lz["ratio"] - 1.0
        encode_mult = (lz["encode_ms"] / na["encode_ms"]
                       if na["encode_ms"] > 0 else float("inf"))
        decode_mult = (lz.get("decode_ms", float("inf")) /
                       na.get("decode_ms", float("inf")))
        ratio_pass = na["ratio"] >= lz["ratio"]
        encode_pass = na["encode_ms"] <= lz["encode_ms"]
        decode_pass = na.get("decode_ms", float("inf")) <= lz.get(
            "decode_ms", float("inf"))
        parity = ratio_pass and encode_pass and decode_pass
        superiority = (ratio_margin >= 0.03 and encode_mult >= 1.5
                       and decode_mult >= 1.25)
        parity_eligible = parity_eligible or parity
        superiority_eligible = superiority_eligible or superiority
        modes[name] = {
            "ratio": na["ratio"], "encode_ms": na["encode_ms"],
            "decode_ms": na.get("decode_ms"),
            "ratio_margin_pct": round(ratio_margin * 100, 2),
            "encode_mult_vs_lzma6": round(encode_mult, 3),
            "decode_mult_vs_lzma6": round(decode_mult, 3),
            "ratio_pass": ratio_pass, "encode_pass": encode_pass,
            "decode_pass": decode_pass, "triple_pass": parity,
            "parity_pass": parity, "superiority_pass": superiority}
    best = mode_rows.get("neural-arith-v11-unified") or mode_rows.get("neural-arith-v10-unified") or mode_rows.get("neural-arith-v9-unified") or mode_rows.get("neural-arith-v8-unified") or mode_rows.get("neural-arith-v7-unified") or next(
        iter(mode_rows.values()))
    return {"eligible": superiority_eligible,
            "parity_eligible": parity_eligible,
            "superiority_eligible": superiority_eligible,
            "ratio_neural": best["ratio"], "ratio_lzma6": lz["ratio"],
            "encode_ms_neural": best["encode_ms"],
            "encode_ms_lzma6": lz["encode_ms"],
            "decode_ms_lzma6": lz.get("decode_ms"),
            "ratio_pass": best["ratio"] >= lz["ratio"],
            "encode_pass": best["encode_ms"] <= lz["encode_ms"],
            "modes": modes,
            "reason": ("superiority gate passed vs lzma6 basement"
                       if superiority_eligible else
                       "superiority gate not passed by any mode; "
                       "ARCHIVAL stays lzma, neural-arith "
                       "explicit-request only (parity_eligible="
                       f"{parity_eligible})")}


REGISTRY = {c.name: c for c in
            [Identity(), Zlib(), Gzip(), Bz2(), Lzma(), StructuredJson(),
             Delta(), Zstd(), OpenZL(), VectorQuant(), NeuralArith()]}


def get_codec(name: str) -> Codec:
    codec = REGISTRY.get(name)
    if codec is None:
        raise ValidationError(f"unknown codec '{name}' (known: {sorted(REGISTRY)})")
    return codec


_REGISTRY_REPORT_CACHE: list[dict] | None = None


def registry_report() -> list[dict]:
    global _REGISTRY_REPORT_CACHE
    if _REGISTRY_REPORT_CACHE is None:
        _REGISTRY_REPORT_CACHE = [REGISTRY[n].describe()
                                  for n in sorted(REGISTRY)]
    return [dict(r) for r in _REGISTRY_REPORT_CACHE]


# ------------------------------------------------------------------ policy
# Named, benchmarked profiles. Stacking happens ONLY inside these.
# Deployment defaults = highest-ranking measured architecture per
# profile (v0.12.0 ranking in docs/BENCHMARKS.md): unified v9
# neural-arith encodes 1.9-3.3x lzma6 at SciFact-superior /
# docs-parity ratio and ~parity decode, beating zstd19 ratio and
# bz2-9 decode; bz2-9 keeps docs ratio crown at half the decode;
# lzma9e ~= lzma6. ARCHIVAL stays lzma: superiority gate
# (ratio+3%/enc1.5x/dec1.25x) not passed broadly. Immune
# dictionary enabled where fabric objects repeat (actual-size
# choice, no single-object regression). Neural defaults require
# the native accelerator; without it select_codec falls back to
# zlib honestly (recorded in metadata), never slow reference.
PROFILES = {
    "RESPONSIVENESS": {"structured": "identity", "bytes": "identity",
                       "vector_bits": 8, "tier_bias": -1,
                       "dictionary": False},
    "BALANCED": {"structured": "structured-json",
                 "bytes": "neural-arith",
                 "bytes_params": {"mode": "unified"},
                 "bytes_fallback": "zlib",
                 "vector_bits": 4, "tier_bias": 0,
                 "dictionary": True},
    "DENSITY": {"structured": "openzl", "bytes": "neural-arith",
                "bytes_params": {"mode": "unified"},
                "bytes_fallback": "lzma",
                "vector_bits": 3, "tier_bias": 1,
                "dictionary": True},
    "LOW-POWER-EDGE": {"structured": "zlib", "bytes": "zlib",
                       "vector_bits": 4, "tier_bias": 0,
                       "deferred_compression": True,
                       "dictionary": False},
    "ARCHIVAL": {"structured": "lzma", "bytes": "lzma",
                 "vector_bits": 2, "tier_bias": 2,
                 "archival_candidate": "neural-arith",
                 "dictionary": True},
}


def select_codec(data_type: str = "bytes", fidelity: str = "exact",
                 profile: str = "BALANCED", requested: str | None = None) -> Codec:
    """CCO policy. Exact fidelity can never receive a lossy codec."""
    if fidelity not in FIDELITIES:
        raise ValidationError(f"fidelity must be one of {FIDELITIES}")
    if requested:
        codec = get_codec(requested)
        if codec.lossy and fidelity == "exact":
            raise ValidationError(
                f"policy: lossy codec '{requested}' forbidden for "
                "exact-fidelity object (canonical originals are never "
                "replaced by lossy derivatives)")
        if not codec.available_explicit():
            raise CodecUnavailable(f"codec '{requested}' unavailable in this "
                                   "environment (see registry report)")
        return codec
    prof = PROFILES.get(profile, PROFILES["BALANCED"])
    if data_type == "vector_f32":
        if fidelity == "exact":
            return REGISTRY["identity"]
        return REGISTRY["vector-quant"]
    if data_type == "structured_json":
        name = prof["structured"]
        if name == "openzl" and not REGISTRY["openzl"].available():
            name = "structured-json"  # honest fallback, recorded in metadata
        return REGISTRY[name]
    if data_type == "numeric_bytes":
        return REGISTRY["delta"]
    # unknown / generic bytes: profile default, honest fallback
    name = prof["bytes"]
    codec = REGISTRY[name]
    if codec.available():
        return codec
    return REGISTRY[prof.get("bytes_fallback", "zlib")]


def encode_with_policy(data: bytes, data_type="bytes", fidelity="exact",
                       profile="BALANCED", requested=None, params=None):
    codec = select_codec(data_type, fidelity, profile, requested)
    p = dict(params or {})
    if not requested and data_type == "bytes":
        prof = PROFILES.get(profile, PROFILES["BALANCED"])
        if codec.name == prof.get("bytes"):
            for k, v in (prof.get("bytes_params") or {}).items():
                p.setdefault(k, v)
    if codec.name == "vector-quant" and "bits" not in p:
        p["bits"] = PROFILES.get(profile, PROFILES["BALANCED"])["vector_bits"]
    encoded, used = codec.encode(data, p)
    meta = {"codec": codec.name, "codec_version": codec.version,
            "profile": profile, "lossy": codec.lossy, "params": used,
            "raw_len": len(data), "stored_len": len(encoded),
            "ratio": round(len(data) / max(1, len(encoded)), 4)}
    return encoded, meta


def decode_with_meta(encoded: bytes, meta: dict) -> bytes:
    codec = get_codec(meta["codec"])
    # neural-arith always decodable via bit-exact reference
    if codec.name != "neural-arith" and not codec.available():
        raise CodecUnavailable(
            f"decoder for '{meta['codec']}' v{meta.get('codec_version')} "
            "unavailable; object preserved, install the codec extra")
    return codec.decode(encoded, meta.get("params") or {})
