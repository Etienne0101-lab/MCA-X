"""v0.14.0: entropy-minimized ctx-BWT v10 (entropy-coded header,
tuned cluster schedule, cyclic dictionary priming)."""
import glob
import lzma
import random
import unittest

from mca_x.util import ValidationError
from mca_x.mxmf import codecs
from mca_x.mxmf import neural_arith9 as v9
from mca_x.mxmf import neural_arith10 as v10

DOCS = [open(p, "rb").read() for p in sorted(glob.glob("docs/*.md"))]
CORPUS = b"\n".join(DOCS)


class CtxBwtV10Tests(unittest.TestCase):
    def test_round_trip_all_modes_edge_cases(self):
        rnd = random.Random(11)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 CORPUS[:8192], CORPUS[:65536], bytes(range(256)) * 40,
                 bytes(rnd.randrange(256) for _ in range(30000)),
                 b"\xf2" * 5000]
        for data in cases:
            for mode in ("unified", "bwt", "lzp-bwt", "lz"):
                enc, params = v10.encode_v10(data, mode=mode,
                                             force_reference=True)
                self.assertEqual(
                    v10.decode_v10(enc, force_reference=True), data,
                    (len(data), mode))
                self.assertEqual(params["format_version"], 10)

    def test_native_bit_exact_with_reference(self):
        if not v10.native_status().get("available"):
            self.skipTest("native accelerator not built")
        for data in (CORPUS[:8192], CORPUS[:65536],
                     bytes(range(256)) * 40):
            for mode in ("unified", "bwt", "lzp-bwt", "lz"):
                enc, _ = v10.encode_v10(data, mode=mode)
                enc_ref, _ = v10.encode_v10(data, mode=mode,
                                            force_reference=True)
                self.assertEqual(enc, enc_ref, mode)
                self.assertEqual(v10.decode_v10(enc), data)

    def test_legacy_v9_stream_decodes_via_codec(self):
        data = CORPUS[:16384]
        enc, _ = v9.encode_v9(data, force_reference=True)
        self.assertEqual(codecs.get_codec("neural-arith").decode(enc),
                         data)

    def test_codec_default_is_v11_legacy_v10_mode(self):
        codec = codecs.get_codec("neural-arith")
        self.assertEqual(codec.version, "11")
        data = CORPUS[:16384]
        enc, params = codec.encode(data, {"force_reference": True})
        self.assertEqual(enc[4], 11)
        self.assertEqual(codec.decode(enc), data)
        enc10, _ = codec.encode(
            data, {"mode": "unified-v10", "force_reference": True})
        self.assertEqual(enc10[4], 10)
        self.assertEqual(codec.decode(enc10), data)

    def test_corruption_refused(self):
        data = CORPUS[:16384]
        enc, _ = v10.encode_v10(data, force_reference=True)
        for bad in (enc[:60], enc[:-10],
                    enc[:70] + bytes([enc[70] ^ 0xFF]) + enc[71:],
                    b"MXNA\x0a" + b"\x00" * 60):
            with self.assertRaises(ValidationError):
                v10.decode_v10(bad, force_reference=True)

    def test_dictionary_priming_and_refusal(self):
        dictionary = CORPUS[:65536]
        data = CORPUS[65536:131072]
        enc, params = v10.encode_v10(data, dictionary=dictionary,
                                     dictionary_version=3,
                                     force_reference=True)
        self.assertEqual(
            v10.decode_v10(enc, dictionary=dictionary), data)
        cold, _ = v10.encode_v10(data, force_reference=True)
        if params["segment_paths"] == ["dict-lz"]:
            self.assertLess(len(enc), len(cold))
            with self.assertRaises(ValidationError):
                v10.decode_v10(enc)
            with self.assertRaises(ValidationError):
                v10.decode_v10(enc, dictionary=b"wrong" * 1000)

    def test_cyclic_dictionary_converges(self):
        # Cyclic logic: each cycle's dictionary is the prior
        # cycles' output material; cumulative stored bytes must
        # beat cold encoding of the same chunks.
        if not v10.native_status().get("available"):
            self.skipTest("native accelerator not built")
        chunks = [CORPUS[i * 32768:(i + 1) * 32768] for i in range(4)]
        cold_total = cyclic_total = 0
        for i, chunk in enumerate(chunks):
            cold, _ = v10.encode_v10(chunk)
            cold_total += len(cold)
            if i == 0:
                cyclic_total += len(cold)
            else:
                dictionary = b"".join(chunks[:i])[-131072:]
                enc, _ = v10.encode_v10(chunk, dictionary=dictionary,
                                        dictionary_version=i)
                self.assertEqual(
                    v10.decode_v10(enc, dictionary=dictionary), chunk)
                cyclic_total += len(enc)
        self.assertLess(cyclic_total, cold_total)

    def test_ratio_beats_lzma6_on_docs_64k(self):
        # Superiority-blocker progress: v10 ratio ahead of the
        # lzma6 basement on docs-class material at 64 KB (the
        # +3% superiority margin is not yet cleared cold; see
        # docs/BENCHMARKS.md v0.14.0).
        if not v10.native_status().get("available"):
            self.skipTest("native accelerator not built")
        parts = []
        for pattern in ("docs/*.md", "README.md", "CHANGELOG.md",
                        "mca_x/**/*.py", "tests/*.py"):
            for path in sorted(glob.glob(pattern, recursive=True)):
                with open(path, "rb") as f:
                    parts.append(f.read())
        data = b"\n".join(parts)[:65536]
        enc, _ = v10.encode_v10(data)
        self.assertLess(len(enc), len(lzma.compress(data, preset=6)))

    def test_gate_recognizes_v10_rows(self):
        rows = [
            {"codec": "lzma6", "ratio": 3.0, "encode_ms": 100.0,
             "decode_ms": 10.0},
            {"codec": "neural-arith-v10-unified", "ratio": 3.2,
             "encode_ms": 50.0, "decode_ms": 7.0},
        ]
        gate = codecs.neural_archival_gate(rows)
        self.assertTrue(gate["superiority_eligible"])
        self.assertIn("neural-arith-v10-unified", gate["modes"])


if __name__ == "__main__":
    unittest.main()
