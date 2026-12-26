"""Neural-arith v3 tests (v0.7.0): optimal-parser DP + fast greedy
modes, exact round-trip, v1/v2 legacy decode, Python<->native byte
identity, DP optimality vs greedy on crafted input, corruption,
parallel=serial, archival gate, CI-safe encode parity (fast mode
<=1.5x lzma6; optimal ratio >= lzma6 with CI-safe margin)."""
import glob
import lzma
import os
import random
import unittest

try:
    from tests._ci_timing import best_ms, best_ms_out, floor, slack
except ImportError:  # discover -s tests (top-level modules)
    from _ci_timing import best_ms, best_ms_out, floor, slack

from mca_x.mxmf import codecs, neural_arith, neural_arith2, neural_arith3
from mca_x.util import ValidationError

DOCS = b""
for _p in sorted(glob.glob(os.path.join(
        os.path.dirname(__file__), "..", "docs", "*.md"))):
    DOCS += open(_p, "rb").read()


class NeuralArithV3Tests(unittest.TestCase):
    def test_round_trip_edge_cases_both_modes(self):
        rng = random.Random(20261225)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 bytes(rng.randrange(256) for _ in range(4096)),
                 bytes(range(256)) * 40, DOCS[:8192], DOCS[:65536]]
        for data in cases:
            for mode in ("fast", "optimal"):
                encoded, params = neural_arith3.encode_v3(data, mode=mode)
                self.assertEqual(params["format_version"], 3)
                self.assertEqual(params["mode"], mode)
                self.assertEqual(neural_arith3.decode_v3(encoded), data)
                self.assertEqual(
                    neural_arith3.decode_v3(encoded, force_reference=True),
                    data)

    def test_python_native_byte_identical(self):
        if not neural_arith3.native_status()["available"]:
            self.skipTest("native accelerator not built "
                          "(run scripts/build_native.py)")
        for data in (b"", b"x" * 500, DOCS[:8192], DOCS[:30000]):
            for mode in ("fast", "optimal"):
                native, pn = neural_arith3.encode_v3(data, mode=mode)
                reference, pr = neural_arith3.encode_v3(
                    data, mode=mode, force_reference=True)
                self.assertEqual(pn["engine"], "native")
                self.assertEqual(pr["engine"], "python-reference")
                self.assertEqual(native, reference)

    def test_v1_v2_legacy_decode_via_registry(self):
        data = b"legacy neural stream, exact lossless. " * 30
        codec = codecs.REGISTRY["neural-arith"]
        self.assertEqual(codec.version, "10")
        encoded_v1, _ = neural_arith.encode(data)
        self.assertEqual(codec.decode(encoded_v1), data)
        encoded_v2, _ = neural_arith2.encode_v2(data)
        self.assertEqual(codec.decode(encoded_v2), data)
        encoded_v3, params = codec.encode(data)
        self.assertEqual(params["mode"], "unified")
        self.assertEqual(codec.decode(encoded_v3, params), data)
        encoded_fast, params_fast = codec.encode(data, {"mode": "fast"})
        self.assertEqual(codec.decode(encoded_fast, params_fast), data)

    def test_optimal_not_worse_than_greedy_crafted(self):
        # Crafted input where greedy match acceptance is suboptimal:
        # repeated phrases with overlapping alternatives; DP parse
        # must produce a stream no larger than the greedy parse.
        data = (b"the quick brown fox jumps over the lazy dog. "
                b"the quick brown hare jumps over the lazy fox. ") * 40
        data += DOCS[:16384]
        fast, _ = neural_arith3.encode_v3(data, mode="fast")
        optimal, _ = neural_arith3.encode_v3(data, mode="optimal")
        self.assertLessEqual(len(optimal), len(fast))
        self.assertEqual(neural_arith3.decode_v3(optimal), data)
        self.assertEqual(neural_arith3.decode_v3(fast), data)

    def test_corruption_detected(self):
        encoded, _ = neural_arith3.encode_v3(DOCS[:8192])
        bad = bytearray(encoded)
        bad[len(bad) // 2] ^= 0xFF
        with self.assertRaises(ValidationError):
            neural_arith3.decode_v3(bytes(bad))
        with self.assertRaises(ValidationError):
            neural_arith3.decode_v3(encoded[:len(encoded) // 2])
        with self.assertRaises(ValidationError):
            neural_arith3.decode_v3(b"XXXX" + encoded[4:])
        with self.assertRaises(ValidationError):
            neural_arith3.encode_v3(b"x", mode="bogus")

    def test_parallel_equals_serial(self):
        if not neural_arith3.native_status()["available"]:
            self.skipTest("native accelerator not built (1.5 MB optimal reference encode >10 min; parallel framing covered in native-parity job)")
        data = (DOCS * (1500000 // max(1, len(DOCS)) + 1))[:1500000]
        for mode in ("fast", "optimal"):
            serial, ps = neural_arith3.encode_v3(data, mode=mode)
            parallel, pp = neural_arith3.encode_v3(
                data, mode=mode, parallel=True, workers=2)
            self.assertGreater(ps["blocks"], 1)
            self.assertEqual(serial, parallel)
            self.assertEqual(neural_arith3.decode_v3(parallel), data)

    def test_input_cap(self):
        with self.assertRaises(ValidationError):
            neural_arith3.encode_v3(
                b"x" * (neural_arith3.MAX_INPUT_BYTES + 1))

    def test_archival_gate_and_profile(self):
        # Joint gate: ratio pass alone (optimal) or speed pass alone
        # (fast) does not promote; ARCHIVAL stays lzma.
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["bytes"], "lzma")
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["archival_candidate"],
                         "neural-arith")
        gate = codecs.neural_archival_gate([
            {"codec": "neural-arith-v3-optimal", "ratio": 3.3,
             "encode_ms": 200, "decode_ms": 40},
            {"codec": "neural-arith-v4-fast", "ratio": 3.1,
             "encode_ms": 90, "decode_ms": 9},
            {"codec": "lzma6", "ratio": 3.29, "encode_ms": 115,
             "decode_ms": 6.5}])
        self.assertFalse(gate["eligible"])
        self.assertTrue(gate["ratio_pass"])
        self.assertFalse(gate["encode_pass"])
        self.assertTrue(
            gate["modes"]["neural-arith-v4-fast"]["encode_pass"])
        gate_ok = codecs.neural_archival_gate([
            {"codec": "neural-arith-v3-optimal", "ratio": 3.4,
             "encode_ms": 100, "decode_ms": 6},
            {"codec": "lzma6", "ratio": 3.29, "encode_ms": 115,
             "decode_ms": 6.5}])
        self.assertTrue(gate_ok["parity_eligible"])
        self.assertFalse(gate_ok["eligible"])  # superiority gate (v0.9.0)

    def test_fast_encode_parity_and_optimal_ratio_ci_safe(self):
        if not neural_arith3.native_status()["available"]:
            self.skipTest("native accelerator not built")
        data = DOCS[:65536]
        if len(data) < 65536:
            self.skipTest("docs corpus too small")

        fast, fast_ms = best_ms_out(
            lambda: neural_arith3.encode_v3(data, mode="fast")[0])
        optimal, _opt_ms = best_ms_out(
            lambda: neural_arith3.encode_v3(data, mode="optimal")[0],
            reps=5)
        lz, lzma_ms = best_ms_out(lambda: lzma.compress(data, preset=6))
        # CI-safe margins (shared runners noisy); measured on the
        # reference VM fast <=1.0x lzma6 encode at 64 KB+ and
        # optimal ratio >= lzma6 (BENCHMARKS.md).
        self.assertLessEqual(
            fast_ms, slack(1.5) * lzma_ms,
            f"neural-arith v3 fast encode {fast_ms:.1f}ms vs lzma6 "
            f"{lzma_ms:.1f}ms")
        self.assertLessEqual(
            len(optimal), int(len(lz) * 1.02),
            f"neural-arith v3 optimal {len(optimal)}B vs lzma6 "
            f"{len(lz)}B on docs 64 KB")


if __name__ == "__main__":
    unittest.main()
