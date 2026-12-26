"""Neural-arith v8 clustered-CDF BWT + LZP tests (v0.10.0).

lzma6 is the basement benchmark: parity gate = all metrics >=
lzma6; superiority gate = ratio +3%, encode 1.5x, decode 1.25x.
ARCHIVAL promotion requires superiority broadly (not met
measured v0.10.0: docs ratio +0.3/+0.4%, large-size decode
1.0-1.2x; ARCHIVAL stays lzma).
"""
import glob
import random
import unittest

from mca_x.mxmf import codecs, neural_arith8
from mca_x.util import ValidationError

DOCS = b"\n".join(
    open(p, "rb").read()
    for p in sorted(glob.glob("docs/*.md")) + ["README.md"])


class NeuralArithV8Tests(unittest.TestCase):
    def test_roundtrip_modes_edge_cases(self):
        rng = random.Random(8)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 bytes(rng.randrange(256) for _ in range(4096)),
                 bytes(range(256)) * 40, DOCS[:8192],
                 bytes([0xF2]) * 5000]
        for data in cases:
            for mode in neural_arith8.MODES:
                enc, params = neural_arith8.encode_v8(
                    data, mode=mode, force_reference=True)
                self.assertEqual(params["format_version"], 8)
                self.assertEqual(
                    neural_arith8.decode_v8(enc, force_reference=True),
                    data, (len(data), mode))

    def test_native_reference_byte_identity(self):
        if not neural_arith8.native_status()["available"]:
            self.skipTest("native accelerator not built")
        rng = random.Random(3)
        cases = [DOCS[:8192], DOCS[:16384], DOCS[:65536],
                 bytes(rng.choice(b"abcd ") for _ in range(8192)),
                 b"hello world " * 500, DOCS[:8192] * 8]
        for data in cases:
            for mode in neural_arith8.MODES:
                native, pn = neural_arith8.encode_v8(data, mode=mode)
                reference, pr = neural_arith8.encode_v8(
                    data, mode=mode, force_reference=True)
                self.assertEqual(pn["engine"], "native")
                self.assertEqual(pr["engine"], "python-reference")
                self.assertEqual(native, reference, (len(data), mode))
                self.assertEqual(neural_arith8.decode_v8(native), data)
                self.assertEqual(
                    neural_arith8.decode_v8(native,
                                            force_reference=True), data)

    def test_screening_and_path_choice(self):
        # Text: clustered-CDF BWT kept; LZP screen does not trigger
        # (transformed >= 90% of input on text).
        enc, params = neural_arith8.encode_v8(DOCS[:65536])
        self.assertEqual(params["segment_paths"], ["ctx-bwt"])
        self.assertEqual(neural_arith8.decode_v8(enc), DOCS[:65536])
        # Strongly repetitive: LZP+BWT wins actual-size choice.
        data = DOCS[:8192] * 8
        enc, params = neural_arith8.encode_v8(data)
        self.assertEqual(params["segment_paths"], ["lzp+ctx-bwt"])
        self.assertEqual(neural_arith8.decode_v8(enc), data)
        lzp_enc, _ = neural_arith8.encode_v8(data, mode="lzp-bwt")
        bwt_enc, _ = neural_arith8.encode_v8(data, mode="bwt")
        self.assertLess(len(lzp_enc), len(bwt_enc))

    def test_lzp_roundtrip_and_refusal(self):
        rng = random.Random(11)
        for data in (b"", b"abc", DOCS[:32768],
                     bytes(rng.randrange(256) for _ in range(8192)),
                     b"\xf2" * 100 + b"pattern" * 1000):
            enc = neural_arith8.lzp_encode(data)
            self.assertEqual(neural_arith8.lzp_decode(enc, len(data)),
                             data)
        with self.assertRaises(ValidationError):
            neural_arith8.lzp_decode(b"\xf2\x05", 100)
        with self.assertRaises(ValidationError):
            neural_arith8.lzp_decode(b"abc", 10)

    def test_legacy_decode_via_registry(self):
        data = DOCS[:16384]
        codec = codecs.get_codec("neural-arith")
        self.assertEqual(codec.version, "9")
        encoded, params = codec.encode(data)
        self.assertEqual(params["format_version"], 9)
        self.assertEqual(codec.decode(encoded), data)
        for mode in ("bwt", "lzp-bwt", "lz", "unified-v7", "bwt-v7",
                     "lz-v7", "unified-v6", "optimal", "balanced",
                     "fast", "decode-fast", "accel"):
            encoded, _ = codec.encode(data, {"mode": mode})
            self.assertEqual(codec.decode(encoded), data, mode)

    def test_corruption_refusal(self):
        data = DOCS[:8192]
        for mode in neural_arith8.MODES:
            enc, _ = neural_arith8.encode_v8(data, mode=mode)
            with self.assertRaises(ValidationError):
                neural_arith8.decode_v8(enc[:len(enc) // 2])
            bad = bytearray(enc)
            bad[len(bad) // 2] ^= 0xFF
            with self.assertRaises(ValidationError):
                neural_arith8.decode_v8(bytes(bad))
            badver = bytearray(enc)
            badver[4] = 9
            with self.assertRaises(ValidationError):
                neural_arith8.decode_v8(bytes(badver))
            # corrupt clustered-table selector region
            bad2 = bytearray(enc)
            if len(bad2) > 200:
                bad2[150] ^= 0xFF
                with self.assertRaises(ValidationError):
                    neural_arith8.decode_v8(bytes(bad2))

    def test_parallel_equals_serial(self):
        if not neural_arith8.native_status()["available"]:
            self.skipTest("native accelerator not built")
        data = (DOCS * 12)[:1500000]
        serial, _ = neural_arith8.encode_v8(data)
        parallel, params = neural_arith8.encode_v8(
            data, parallel=True, workers=2)
        self.assertGreater(params["blocks"], 1)
        self.assertEqual(serial, parallel)
        self.assertEqual(neural_arith8.decode_v8(parallel), data)

    def test_gate_tiers_and_archival_stays_lzma(self):
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["bytes"], "lzma")
        gate = codecs.neural_archival_gate([
            {"codec": "neural-arith-v8-unified", "ratio": 3.70,
             "encode_ms": 100.0, "decode_ms": 5.0},
            {"codec": "lzma6", "ratio": 3.62,
             "encode_ms": 110.0, "decode_ms": 6.0}])
        self.assertTrue(gate["parity_eligible"])
        self.assertFalse(gate["superiority_eligible"])
        self.assertFalse(gate["eligible"])
        mode = gate["modes"]["neural-arith-v8-unified"]
        self.assertIn("ratio_margin_pct", mode)
        self.assertIn("decode_mult_vs_lzma6", mode)
        gate_ok = codecs.neural_archival_gate([
            {"codec": "neural-arith-v8-unified", "ratio": 3.80,
             "encode_ms": 60.0, "decode_ms": 4.0},
            {"codec": "lzma6", "ratio": 3.62,
             "encode_ms": 110.0, "decode_ms": 6.0}])
        self.assertTrue(gate_ok["superiority_eligible"])
        self.assertTrue(gate_ok["eligible"])

    def test_encode_decode_superiority_ci_safe(self):
        # Measured v0.10.0 docs 64 KB: encode ~2.3x, decode ~1.5x
        # lzma6; assert conservative floors with wide CI margins.
        if not neural_arith8.native_status()["available"]:
            self.skipTest("native accelerator not built")
        import lzma
        import statistics
        import time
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

        enc, enc_ms = median_ms(
            lambda: neural_arith8.encode_v8(data)[0])
        lz, lz_ms = median_ms(lambda: lzma.compress(data, preset=6))
        _, dec_ms = median_ms(lambda: neural_arith8.decode_v8(enc))
        _, lz_dec_ms = median_ms(lambda: lzma.decompress(lz))
        self.assertEqual(neural_arith8.decode_v8(enc), data)
        self.assertLess(enc_ms * 1.5, lz_ms,
                        "encode superiority floor 1.5x vs lzma6")
        self.assertLess(dec_ms, lz_dec_ms,
                        "decode parity floor vs lzma6 at 64 KB")
        self.assertGreater(len(data) / len(enc),
                           0.95 * len(data) / len(lz),
                           "ratio parity-class vs lzma6")


if __name__ == "__main__":
    unittest.main()
