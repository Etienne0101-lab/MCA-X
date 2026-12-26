"""Neural-arith v7 unified BWT+SA-candidate hybrid tests (v0.9.0).

lzma6 is the basement benchmark: parity gate = all metrics >=
lzma6; superiority gate = ratio +3%, encode 1.5x, decode 1.25x.
ARCHIVAL promotion requires superiority broadly (not met
measured v0.9.0; ARCHIVAL stays lzma).
"""
import glob
import os
import random
import unittest

from mca_x.mxmf import codecs, neural_arith7
from mca_x.util import ValidationError

DOCS = b"\n".join(
    open(p, "rb").read()
    for p in sorted(glob.glob("docs/*.md")) + ["README.md"])


class NeuralArithV7Tests(unittest.TestCase):
    def test_roundtrip_modes_edge_cases(self):
        rng = random.Random(7)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 bytes(rng.randrange(256) for _ in range(4096)),
                 bytes(range(256)) * 40, DOCS[:8192]]
        for data in cases:
            for mode in neural_arith7.MODES:
                enc, params = neural_arith7.encode_v7(
                    data, mode=mode, force_reference=True)
                self.assertEqual(params["format_version"], 7)
                self.assertEqual(
                    neural_arith7.decode_v7(enc, force_reference=True),
                    data, (len(data), mode))

    def test_native_reference_byte_identity(self):
        if not neural_arith7.native_status()["available"]:
            self.skipTest("native accelerator not built")
        rng = random.Random(3)
        cases = [DOCS[:8192], DOCS[:16384],
                 bytes(rng.choice(b"abcd ") for _ in range(8192)),
                 b"hello world " * 500]
        for data in cases:
            for mode in neural_arith7.MODES:
                native, pn = neural_arith7.encode_v7(data, mode=mode)
                reference, pr = neural_arith7.encode_v7(
                    data, mode=mode, force_reference=True)
                self.assertEqual(pn["engine"], "native")
                self.assertEqual(pr["engine"], "python-reference")
                self.assertEqual(native, reference, (len(data), mode))
                self.assertEqual(neural_arith7.decode_v7(native), data)

    def test_screening_and_path_choice(self):
        # Text: sampled mean match <= 24 screens out LZ DP, BWT kept.
        enc, params = neural_arith7.encode_v7(DOCS[:65536])
        self.assertEqual(params["segment_paths"], ["bwt"])
        self.assertEqual(neural_arith7.decode_v7(enc), DOCS[:65536])
        # Highly repetitive with long matches: both paths run,
        # smaller actual payload kept.
        data = DOCS[:8192] * 8
        enc, params = neural_arith7.encode_v7(data)
        self.assertEqual(neural_arith7.decode_v7(enc), data)

    def test_legacy_decode_via_registry(self):
        data = DOCS[:16384]
        codec = codecs.get_codec("neural-arith")
        self.assertEqual(codec.version, "8")
        encoded, params = codec.encode(data)
        self.assertEqual(params["format_version"], 8)
        self.assertEqual(codec.decode(encoded), data)
        for mode in ("bwt", "lz", "unified-v7", "unified-v6", "optimal",
                     "balanced", "fast", "decode-fast", "accel"):
            encoded, _ = codec.encode(data, {"mode": mode})
            self.assertEqual(codec.decode(encoded), data, mode)

    def test_corruption_refusal(self):
        data = DOCS[:8192]
        for mode in neural_arith7.MODES:
            enc, _ = neural_arith7.encode_v7(data, mode=mode)
            with self.assertRaises(ValidationError):
                neural_arith7.decode_v7(enc[:len(enc) // 2])
            bad = bytearray(enc)
            bad[-1] ^= 0xFF
            with self.assertRaises(ValidationError):
                neural_arith7.decode_v7(bytes(bad))
            badver = bytearray(enc)
            badver[4] = 9
            with self.assertRaises(ValidationError):
                neural_arith7.decode_v7(bytes(badver))

    def test_parallel_equals_serial(self):
        if not neural_arith7.native_status()["available"]:
            self.skipTest("native accelerator not built")
        data = (DOCS * 12)[:1500000]
        serial, _ = neural_arith7.encode_v7(data)
        parallel, params = neural_arith7.encode_v7(
            data, parallel=True, workers=2)
        self.assertGreater(params["blocks"], 1)
        self.assertEqual(serial, parallel)
        self.assertEqual(neural_arith7.decode_v7(parallel), data)

    def test_gate_tiers_and_archival_stays_lzma(self):
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["bytes"], "lzma")
        # Parity but not superiority: not eligible for ARCHIVAL.
        gate = codecs.neural_archival_gate([
            {"codec": "neural-arith-v7-unified", "ratio": 3.70,
             "encode_ms": 100.0, "decode_ms": 5.0},
            {"codec": "lzma6", "ratio": 3.62,
             "encode_ms": 110.0, "decode_ms": 6.0}])
        self.assertTrue(gate["parity_eligible"])
        self.assertFalse(gate["superiority_eligible"])
        self.assertFalse(gate["eligible"])
        mode = gate["modes"]["neural-arith-v7-unified"]
        self.assertIn("ratio_margin_pct", mode)
        self.assertIn("encode_mult_vs_lzma6", mode)
        # Superiority: ratio +3%+, encode 1.5x+, decode 1.25x+.
        gate_ok = codecs.neural_archival_gate([
            {"codec": "neural-arith-v7-unified", "ratio": 3.80,
             "encode_ms": 60.0, "decode_ms": 4.0},
            {"codec": "lzma6", "ratio": 3.62,
             "encode_ms": 110.0, "decode_ms": 6.0}])
        self.assertTrue(gate_ok["superiority_eligible"])
        self.assertTrue(gate_ok["eligible"])

    def test_encode_superiority_ci_safe(self):
        # Measured v0.9.0: unified encode ~3x lzma6 on docs 64 KB;
        # assert a conservative 1.5x superiority floor + ratio
        # parity-class, with wide CI margins.
        if not neural_arith7.native_status()["available"]:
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
            lambda: neural_arith7.encode_v7(data)[0])
        lz, lz_ms = median_ms(lambda: lzma.compress(data, preset=6))
        self.assertEqual(neural_arith7.decode_v7(enc), data)
        self.assertLess(enc_ms * 1.5, lz_ms,
                        "encode superiority floor 1.5x vs lzma6")
        self.assertGreater(len(data) / len(enc),
                           0.95 * len(data) / len(lz),
                           "ratio parity-class vs lzma6")


if __name__ == "__main__":
    unittest.main()
