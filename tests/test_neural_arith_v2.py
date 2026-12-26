"""Neural-arith v2 tests (v0.6.0): exact round-trip, v1 legacy decode,
Python<->native byte identity, corruption, parallel=serial, and a
CI-safe encode-parity assertion vs lzma preset 6 (<=1.5x; actual
measured ratios are reported in BENCHMARKS.md)."""
import lzma
import os
import random
import unittest

try:
    from tests._ci_timing import best_ms, best_ms_out, floor, slack
except ImportError:  # discover -s tests (top-level modules)
    from _ci_timing import best_ms, best_ms_out, floor, slack

from mca_x.mxmf import codecs, neural_arith, neural_arith2
from mca_x.util import ValidationError

import glob as _glob
DOCS = b""
for _p in sorted(_glob.glob(os.path.join(os.path.dirname(__file__), "..", "docs", "*.md"))):
    DOCS += open(_p, "rb").read()


class NeuralArithV2Tests(unittest.TestCase):
    def test_round_trip_edge_cases(self):
        rng = random.Random(20261225)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 bytes(rng.randrange(256) for _ in range(4096)),
                 bytes(range(256)) * 40, DOCS[:8192], DOCS[:65536]]
        for data in cases:
            encoded, params = neural_arith2.encode_v2(data)
            self.assertEqual(params["format_version"], 2)
            self.assertEqual(neural_arith2.decode_v2(encoded), data)
            self.assertEqual(
                neural_arith2.decode_v2(encoded, force_reference=True), data)

    def test_python_native_byte_identical(self):
        if not neural_arith2.native_status()["available"]:
            self.skipTest("native accelerator not built "
                          "(run scripts/build_native.py)")
        for data in (b"", b"x" * 500, DOCS[:8192], DOCS[:30000]):
            native, pn = neural_arith2.encode_v2(data)
            reference, pr = neural_arith2.encode_v2(data, force_reference=True)
            self.assertEqual(pn["engine"], "native")
            self.assertEqual(pr["engine"], "python-reference")
            self.assertEqual(native, reference)

    def test_v1_legacy_decode_via_registry(self):
        data = b"legacy neural stream, exact lossless. " * 30
        encoded_v1, _ = neural_arith.encode(data)
        codec = codecs.REGISTRY["neural-arith"]
        self.assertEqual(codec.version, "11")
        self.assertEqual(codec.decode(encoded_v1), data)
        encoded_v2, params = codec.encode(data)
        self.assertEqual(codec.decode(encoded_v2, params), data)

    def test_corruption_detected(self):
        encoded, _ = neural_arith2.encode_v2(DOCS[:8192])
        bad = bytearray(encoded)
        bad[len(bad) // 2] ^= 0xFF
        with self.assertRaises(ValidationError):
            neural_arith2.decode_v2(bytes(bad))
        with self.assertRaises(ValidationError):
            neural_arith2.decode_v2(encoded[:len(encoded) // 2])
        with self.assertRaises(ValidationError):
            neural_arith2.decode_v2(b"XXXX" + encoded[4:])

    def test_parallel_equals_serial(self):
        if not neural_arith2.native_status()["available"]:
            self.skipTest("native accelerator not built (1.5 MB reference encode is minutes-scale; parallel framing covered in native-parity job)")
        data = (DOCS * (1500000 // max(1, len(DOCS)) + 1))[:1500000]  # >1 block (1 MiB)
        serial, ps = neural_arith2.encode_v2(data)
        parallel, pp = neural_arith2.encode_v2(data, parallel=True, workers=2)
        self.assertGreater(ps["blocks"], 1)
        self.assertEqual(serial, parallel)
        self.assertEqual(neural_arith2.decode_v2(parallel), data)

    def test_input_cap(self):
        with self.assertRaises(ValidationError):
            neural_arith2.encode_v2(b"x" * (neural_arith2.MAX_INPUT_BYTES + 1))

    def test_archival_gate_and_profile(self):
        # ARCHIVAL default stays lzma until the measured gate passes;
        # neural-arith is the named candidate, explicit-request only.
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["bytes"], "lzma")
        self.assertEqual(codecs.PROFILES["ARCHIVAL"]["archival_candidate"],
                         "neural-arith")
        gate = codecs.neural_archival_gate([
            {"codec": "neural-arith-v2", "ratio": 3.0, "encode_ms": 10},
            {"codec": "lzma6", "ratio": 3.1, "encode_ms": 20}])
        self.assertFalse(gate["eligible"])

    def test_encode_parity_with_lzma6_ci_safe(self):
        if not neural_arith2.native_status()["available"]:
            self.skipTest("native accelerator not built")
        data = DOCS[:65536]
        if len(data) < 65536:
            self.skipTest("docs corpus too small")

        neural_ms = best_ms(lambda: neural_arith2.encode_v2(data))
        lzma_ms = best_ms(lambda: lzma.compress(data, preset=6))
        # CI-safe margin (shared runners are noisy); measured parity
        # on the reference VM is <=1.0x at 64KB+ (BENCHMARKS.md).
        self.assertLessEqual(
            neural_ms, slack(1.5) * lzma_ms,
            f"neural-arith v2 encode {neural_ms:.1f}ms vs lzma6 "
            f"{lzma_ms:.1f}ms (ratio {neural_ms / lzma_ms:.2f}x)")


if __name__ == "__main__":
    unittest.main()
