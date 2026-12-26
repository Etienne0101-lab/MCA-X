"""Neural-arith v4/v5 tests (v0.7.0 CaSPAC): decode-fast matched-
literal trees (v4 fast/balanced), causal-snapshot rANS (v5
decode-fast/accel), exact round-trip, legacy decode, Python<->
native byte identity, corruption/snapshot refusal, parallel=
serial, triple gate, CI-safe encode/decode parity margins."""
import glob
import lzma
import os
import random
import unittest

try:
    from tests._ci_timing import best_ms, best_ms_out, floor, slack
except ImportError:  # discover -s tests (top-level modules)
    from _ci_timing import best_ms, best_ms_out, floor, slack

from mca_x.mxmf import (codecs, neural_arith, neural_arith2,
                        neural_arith3, neural_arith4)
from mca_x.util import ValidationError

DOCS = b""
for _p in sorted(glob.glob(os.path.join(
        os.path.dirname(__file__), "..", "docs", "*.md"))):
    DOCS += open(_p, "rb").read()


class NeuralArithV45Tests(unittest.TestCase):
    def test_round_trip_edge_cases_all_modes(self):
        rng = random.Random(20261225)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 bytes(rng.randrange(256) for _ in range(4096)),
                 bytes(range(256)) * 40, DOCS[:8192], DOCS[:65536]]
        for data in cases:
            for mode in ("fast", "balanced"):
                encoded, params = neural_arith4.encode_v4(data, mode=mode)
                self.assertEqual(params["format_version"], 4)
                self.assertEqual(neural_arith4.decode_v4(encoded), data)
                self.assertEqual(
                    neural_arith4.decode_v4(encoded, force_reference=True),
                    data)
            for mode in ("decode-fast", "accel"):
                encoded, params = neural_arith4.encode_v5(data, mode=mode)
                self.assertEqual(params["format_version"], 5)
                self.assertEqual(params["snapshot_bytes"], 0)
                self.assertEqual(neural_arith4.decode_v5(encoded), data)
                self.assertEqual(
                    neural_arith4.decode_v5(encoded, force_reference=True),
                    data)

    def test_python_native_byte_identical(self):
        if not neural_arith4.native_status()["available"]:
            self.skipTest("native accelerator not built "
                          "(run scripts/build_native.py)")
        for data in (b"", b"x" * 500, DOCS[:8192], DOCS[:30000]):
            for mode in ("fast", "balanced"):
                native, pn = neural_arith4.encode_v4(data, mode=mode)
                reference, pr = neural_arith4.encode_v4(
                    data, mode=mode, force_reference=True)
                self.assertEqual(pn["engine"], "native")
                self.assertEqual(pr["engine"], "python-reference")
                self.assertEqual(native, reference)
            for mode in ("decode-fast", "accel"):
                native, pn = neural_arith4.encode_v5(data, mode=mode)
                reference, pr = neural_arith4.encode_v5(
                    data, mode=mode, force_reference=True)
                self.assertEqual(native, reference)

    def test_legacy_decode_via_registry(self):
        data = b"legacy neural stream, exact lossless. " * 30
        codec = codecs.REGISTRY["neural-arith"]
        self.assertEqual(codec.version, "11")
        for encoded, _ in (neural_arith.encode(data),
                           neural_arith2.encode_v2(data),
                           neural_arith3.encode_v3(data),
                           neural_arith4.encode_v4(data),
                           neural_arith4.encode_v5(data)):
            self.assertEqual(codec.decode(encoded), data)
        for mode in codec.MODES:
            if mode == "dict":
                continue  # requires immune dictionary (v9 tests)
            encoded, params = codec.encode(data, {"mode": mode})
            self.assertEqual(params["mode"], mode)
            self.assertEqual(codec.decode(encoded, params), data)
        with self.assertRaises(ValidationError):
            codec.encode(data, {"mode": "bogus"})

    def test_corruption_and_snapshot_refusal(self):
        # v5 causal snapshot is derived from decoded tokens; any
        # payload corruption desynchronizes counts/CDFs and must be
        # refused (symbol-count/offset checks or SHA-256).
        for encode, decode in ((neural_arith4.encode_v4,
                                neural_arith4.decode_v4),
                               (neural_arith4.encode_v5,
                                neural_arith4.decode_v5)):
            encoded, _ = encode(DOCS[:32768])
            bad = bytearray(encoded)
            bad[len(bad) // 2] ^= 0xFF
            with self.assertRaises(ValidationError):
                decode(bytes(bad))
            with self.assertRaises(ValidationError):
                decode(encoded[:len(encoded) // 2])
            with self.assertRaises(ValidationError):
                decode(b"XXXX" + encoded[4:])
            badver = bytearray(encoded)
            badver[4] = 9
            with self.assertRaises(ValidationError):
                decode(bytes(badver))

    def test_parallel_equals_serial(self):
        if not neural_arith4.native_status()["available"]:
            self.skipTest("native accelerator not built (1.5 MB reference encode is minutes-scale; parallel framing covered in native-parity job)")
        data = (DOCS * (1500000 // max(1, len(DOCS)) + 1))[:1500000]
        for encode, decode, mode in (
                (neural_arith4.encode_v4, neural_arith4.decode_v4, "fast"),
                (neural_arith4.encode_v5, neural_arith4.decode_v5,
                 "decode-fast")):
            serial, ps = encode(data, mode=mode)
            parallel, pp = encode(data, mode=mode, parallel=True, workers=2)
            self.assertGreater(ps["blocks"], 1)
            self.assertEqual(serial, parallel)
            self.assertEqual(decode(parallel), data)

    def test_triple_gate_pareto(self):
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["bytes"], "lzma")
        gate = codecs.neural_archival_gate([
            {"codec": "neural-arith-v3-optimal", "ratio": 3.3,
             "encode_ms": 200, "decode_ms": 40},
            {"codec": "neural-arith-v5-decode-fast", "ratio": 3.0,
             "encode_ms": 60, "decode_ms": 6},
            {"codec": "lzma6", "ratio": 3.29, "encode_ms": 115,
             "decode_ms": 6.5}])
        self.assertFalse(gate["eligible"])
        modes = gate["modes"]
        self.assertTrue(modes["neural-arith-v3-optimal"]["ratio_pass"])
        self.assertFalse(modes["neural-arith-v3-optimal"]["decode_pass"])
        self.assertTrue(modes["neural-arith-v5-decode-fast"]["encode_pass"])
        self.assertTrue(modes["neural-arith-v5-decode-fast"]["decode_pass"])
        self.assertFalse(modes["neural-arith-v5-decode-fast"]["ratio_pass"])
        gate_ok = codecs.neural_archival_gate([
            {"codec": "neural-arith-v5-accel", "ratio": 3.4,
             "encode_ms": 100, "decode_ms": 6},
            {"codec": "lzma6", "ratio": 3.29, "encode_ms": 115,
             "decode_ms": 6.5}])
        self.assertTrue(gate_ok["parity_eligible"])
        self.assertFalse(gate_ok["eligible"])  # superiority gate (v0.9.0)

    def test_decode_fast_parity_ci_safe(self):
        if not neural_arith4.native_status()["available"]:
            self.skipTest("native accelerator not built")
        data = DOCS[:65536]
        if len(data) < 65536:
            self.skipTest("docs corpus too small")

        enc5, enc5_ms = best_ms_out(
            lambda: neural_arith4.encode_v5(data, mode="decode-fast")[0])
        _back, dec5_ms = best_ms_out(lambda: neural_arith4.decode_v5(enc5))
        enc4, _enc4_ms = best_ms_out(
            lambda: neural_arith4.encode_v4(data, mode="fast")[0],
            reps=5)
        _back4, dec4_ms = best_ms_out(
            lambda: neural_arith4.decode_v4(enc4), reps=5)
        lz, lz_enc_ms = best_ms_out(lambda: lzma.compress(data, preset=6))
        _lzback, lz_dec_ms = best_ms_out(lambda: lzma.decompress(lz))
        # CI-safe margins; measured on reference VM v5 decode-fast
        # encode and decode both beat lzma6 at 64 KB+, v4 decode
        # ~0.7x lzma6 speed (BENCHMARKS.md).
        self.assertLessEqual(enc5_ms, slack(1.5) * lz_enc_ms,
                             f"v5 encode {enc5_ms:.1f}ms vs lzma6 "
                             f"{lz_enc_ms:.1f}ms")
        self.assertLessEqual(dec5_ms, slack(1.5) * lz_dec_ms,
                             f"v5 decode {dec5_ms:.1f}ms vs lzma6 "
                             f"{lz_dec_ms:.1f}ms")
        self.assertLessEqual(dec4_ms, slack(2.5) * lz_dec_ms,
                             f"v4 decode {dec4_ms:.1f}ms vs lzma6 "
                             f"{lz_dec_ms:.1f}ms")


if __name__ == "__main__":
    unittest.main()
