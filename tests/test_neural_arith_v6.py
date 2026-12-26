"""Neural-arith v6 unified tests (v0.8.0): single unified mode
(accelerated optimal DP + matched-literal trees + binary rANS),
exact round-trip, legacy v1-v5 decode via registry, Python<->
native byte identity, corruption refusal, parallel=serial,
unified default + triple gate, CI-safe parity margins."""
import glob
import lzma
import os
import random
import statistics
import time
import unittest

from mca_x.mxmf import (codecs, neural_arith, neural_arith2,
                        neural_arith3, neural_arith4, neural_arith6)
from mca_x.util import ValidationError

DOCS = b""
for _p in sorted(glob.glob(os.path.join(
        os.path.dirname(__file__), "..", "docs", "*.md"))):
    DOCS += open(_p, "rb").read()


class NeuralArithV6Tests(unittest.TestCase):
    def test_round_trip_edge_cases(self):
        rng = random.Random(20261226)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 bytes(rng.randrange(256) for _ in range(4096)),
                 bytes(range(256)) * 40, DOCS[:8192], DOCS[:65536],
                 DOCS[:200000]]
        for data in cases:
            encoded, params = neural_arith6.encode_v6(data)
            self.assertEqual(params["format_version"], 6)
            self.assertEqual(params["mode"], "unified")
            self.assertEqual(neural_arith6.decode_v6(encoded), data)
            self.assertEqual(
                neural_arith6.decode_v6(encoded, force_reference=True),
                data)

    def test_python_native_byte_identical(self):
        if not neural_arith6.native_status()["available"]:
            self.skipTest("native accelerator not built "
                          "(run scripts/build_native.py)")
        for data in (b"", b"x" * 500, DOCS[:8192], DOCS[:65536]):
            native, pn = neural_arith6.encode_v6(data)
            reference, pr = neural_arith6.encode_v6(
                data, force_reference=True)
            self.assertEqual(pn["engine"], "native")
            self.assertEqual(pr["engine"], "python-reference")
            self.assertEqual(native, reference)

    def test_legacy_decode_via_registry(self):
        data = DOCS[:16384]
        codec = codecs.get_codec("neural-arith")
        self.assertEqual(codec.version, "8")
        # default mode is unified v8 (v0.10.0)
        encoded, params = codec.encode(data)
        self.assertEqual(params["format_version"], 8)
        self.assertEqual(codec.decode(encoded), data)
        # legacy streams still decode through the registry
        for mode in ("unified-v6", "optimal", "balanced", "fast",
                     "decode-fast", "accel"):
            encoded, _ = codec.encode(data, {"mode": mode})
            self.assertEqual(codec.decode(encoded), data, mode)
        v2, _ = neural_arith2.encode_v2(data)
        self.assertEqual(codec.decode(v2), data)
        v1, _ = neural_arith.encode(data[:4096])
        self.assertEqual(codec.decode(v1), data[:4096])

    def test_corruption_refusal(self):
        data = DOCS[:16384]
        encoded, _ = neural_arith6.encode_v6(data)
        bad = bytearray(encoded)
        bad[-5] ^= 0xFF
        with self.assertRaises(ValidationError):
            neural_arith6.decode_v6(bytes(bad))
        with self.assertRaises(ValidationError):
            neural_arith6.decode_v6(encoded[:len(encoded) // 2])
        with self.assertRaises(ValidationError):
            neural_arith6.decode_v6(b"XXXX" + encoded[4:])
        wrong_version = bytearray(encoded)
        wrong_version[4] = 9
        with self.assertRaises(ValidationError):
            neural_arith6.decode_v6(bytes(wrong_version))

    def test_parallel_equals_serial(self):
        if not neural_arith6.native_status()["available"]:
            self.skipTest("native accelerator not built")
        data = (DOCS * 3)[:1500000]
        serial, _ = neural_arith6.encode_v6(data)
        parallel, params = neural_arith6.encode_v6(
            data, parallel=True, workers=2)
        self.assertEqual(serial, parallel)
        self.assertEqual(neural_arith6.decode_v6(parallel), data)

    def test_unified_gate_and_archival_stays_lzma(self):
        # Measured v0.8.0: unified does not pass the triple gate
        # broadly, so ARCHIVAL stays lzma (honest gate).
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["bytes"], "lzma")
        gate = codecs.neural_archival_gate([
            {"codec": "neural-arith-v6-unified", "ratio": 3.55,
             "encode_ms": 100.0, "decode_ms": 9.0},
            {"codec": "lzma6", "ratio": 3.62,
             "encode_ms": 110.0, "decode_ms": 6.0}])
        self.assertFalse(gate["eligible"])
        mode = gate["modes"]["neural-arith-v6-unified"]
        self.assertFalse(mode["ratio_pass"])
        self.assertTrue(mode["encode_pass"])
        self.assertFalse(mode["decode_pass"])
        gate_ok = codecs.neural_archival_gate([
            {"codec": "neural-arith-v6-unified", "ratio": 3.70,
             "encode_ms": 100.0, "decode_ms": 5.0},
            {"codec": "lzma6", "ratio": 3.62,
             "encode_ms": 110.0, "decode_ms": 6.0}])
        self.assertTrue(gate_ok["parity_eligible"])
        self.assertFalse(gate_ok["eligible"])  # superiority gate (v0.9.0)

    def test_ci_safe_parity_margins(self):
        if not neural_arith6.native_status()["available"]:
            self.skipTest("native accelerator not built")
        data = DOCS[:65536]
        if len(data) < 65536:
            self.skipTest("docs corpus too small")

        def median_ms(fn, reps=5):
            fn()
            ts = []
            out = None
            for _ in range(reps):
                t0 = time.perf_counter()
                out = fn()
                ts.append((time.perf_counter() - t0) * 1000)
            return out, statistics.median(ts)

        comp, enc_ms = median_ms(
            lambda: neural_arith6.encode_v6(data)[0])
        _, dec_ms = median_ms(lambda: neural_arith6.decode_v6(comp))
        lz = lzma.compress(data, preset=6)
        _, lz_enc_ms = median_ms(lambda: lzma.compress(data, preset=6))
        _, lz_dec_ms = median_ms(lambda: lzma.decompress(lz))
        # CI-safe margins around measured v0.8.0 values (ratio
        # within ~2% of lzma6, encode near parity, decode below):
        self.assertGreaterEqual(len(data) / len(comp),
                                0.95 * len(data) / len(lz))
        self.assertLessEqual(enc_ms, 1.6 * lz_enc_ms)
        self.assertLessEqual(dec_ms, 2.0 * lz_dec_ms)


if __name__ == "__main__":
    unittest.main()
