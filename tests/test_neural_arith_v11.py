"""v0.15.0: fused-ctx BWT v11 (decode lever, peak preservation).

Fused (zero-run, literal) tokens with finer classes, factorized
clustered CDF tables in the v10 entropy-coded header, 14-bit
rANS precision; ctx-BWT v10 path preserved as explicit ``ctx``
mode and actual-size candidate below 64 KB in ``unified``.
"""
import glob
import os
import random
import unittest

from mca_x.util import ValidationError
from mca_x.mxmf import codecs
from mca_x.mxmf import neural_arith10 as v10
from mca_x.mxmf import neural_arith11 as v11

DOCS = [open(p, "rb").read() for p in sorted(glob.glob("docs/*.md"))]
CORPUS = b"\n".join(DOCS)


class FusedCtxV11Tests(unittest.TestCase):
    def test_round_trip_all_modes_edge_cases(self):
        rnd = random.Random(11)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 CORPUS[:8192], CORPUS[:65536], bytes(range(256)) * 40,
                 bytes(rnd.randrange(256) for _ in range(30000)),
                 b"\xf2" * 5000]
        for data in cases:
            for mode in ("unified", "bwt", "lzp-bwt", "lz", "ctx"):
                enc, params = v11.encode_v11(data, mode=mode,
                                             force_reference=True)
                self.assertEqual(
                    v11.decode_v11(enc, force_reference=True), data,
                    (len(data), mode))
                self.assertEqual(params["format_version"], 11)

    def test_native_bit_exact_with_reference(self):
        if not v11.native_status().get("available"):
            self.skipTest("native accelerator not built")
        for data in (CORPUS[:8192], CORPUS[:65536],
                     bytes(range(256)) * 40):
            for mode in ("unified", "bwt", "lzp-bwt", "lz", "ctx"):
                enc, _ = v11.encode_v11(data, mode=mode)
                enc_ref, _ = v11.encode_v11(data, mode=mode,
                                            force_reference=True)
                self.assertEqual(enc, enc_ref, mode)
                self.assertEqual(v11.decode_v11(enc), data)
                self.assertEqual(
                    v11.decode_v11(enc_ref, force_reference=True), data)

    def test_full_alphabet_falls_back_to_ctx_path(self):
        # all 256 byte values + sentinel = 257 present: fused path
        # cannot represent it, ctx path must be selected exactly
        data = bytes(range(256)) * 40
        enc, params = v11.encode_v11(data, mode="bwt",
                                     force_reference=True)
        self.assertEqual(params["segment_paths"], ["ctx-bwt"])
        self.assertEqual(v11.decode_v11(enc, force_reference=True), data)

    def test_ctx_alpha_257_native_decode(self):
        # 255 distinct byte values + sentinel: npresent=256,
        # alpha=257 (u8 alias would overflow; legacy decoder)
        if not v11.native_status().get("available"):
            self.skipTest("native accelerator not built")
        rnd = random.Random(42)
        for _ in range(9):
            n = rnd.randrange(5000)
            data = bytes(rnd.randrange(256) for _ in range(n))
            rnd.random()
        self.assertEqual(len(set(data)), 255)
        enc, params = v11.encode_v11(data)
        self.assertEqual(params["segment_paths"], ["ctx-bwt"])
        self.assertEqual(v11.decode_v11(enc), data)
        enc10, _ = v10.encode_v10(data, mode="bwt")
        self.assertEqual(v10.decode_v10(enc10), data)

    def test_unified_small_input_actual_size_selection(self):
        # peak-ratio preservation: below 64 KB unified encodes both
        # fused and ctx and keeps the smaller (path in metadata)
        data = CORPUS[:8192]
        enc, params = v11.encode_v11(data, force_reference=True)
        fused, _ = v11.encode_v11(data, mode="bwt",
                                  force_reference=True)
        ctx, _ = v11.encode_v11(data, mode="ctx",
                                force_reference=True)
        self.assertEqual(len(enc), min(len(fused), len(ctx)))
        self.assertIn(params["segment_paths"][0],
                      ("fused-ctx-bwt", "ctx-bwt"))

    def test_legacy_v10_stream_decodes_via_codec(self):
        data = CORPUS[:16384]
        enc, _ = v10.encode_v10(data, force_reference=True)
        self.assertEqual(codecs.get_codec("neural-arith").decode(enc),
                         data)

    def test_codec_default_is_v11(self):
        codec = codecs.get_codec("neural-arith")
        self.assertEqual(codec.version, "11")
        data = CORPUS[:16384]
        enc, params = codec.encode(data, {"force_reference": True})
        self.assertEqual(enc[4], 11)
        self.assertEqual(codec.decode(enc), data)
        enc_ctx, _ = codec.encode(
            data, {"mode": "ctx", "force_reference": True})
        self.assertEqual(codec.decode(enc_ctx), data)

    def test_corruption_refused(self):
        data = CORPUS[:16384]
        enc, _ = v11.encode_v11(data, mode="bwt",
                                force_reference=True)
        for bad in (enc[:60], enc[:-10],
                    enc[:70] + bytes([enc[70] ^ 0xFF]) + enc[71:],
                    b"MXNA\x0b" + b"\x00" * 60):
            with self.assertRaises(ValidationError):
                v11.decode_v11(bad, force_reference=True)
            with self.assertRaises(ValidationError):
                v11.decode_v11(bad)

    def test_dictionary_priming_and_refusal(self):
        dictionary = CORPUS[:65536]
        data = CORPUS[65536:131072]
        enc, params = v11.encode_v11(data, dictionary=dictionary,
                                     dictionary_version=3,
                                     force_reference=True)
        self.assertEqual(
            v11.decode_v11(enc, dictionary=dictionary), data)
        enc_dict, _ = v11.encode_v11(
            data, mode="dict", dictionary=dictionary,
            dictionary_version=3, force_reference=True)
        self.assertEqual(
            v11.decode_v11(enc_dict, dictionary=dictionary), data)
        with self.assertRaises(ValidationError):
            v11.decode_v11(enc_dict)
        with self.assertRaises(ValidationError):
            v11.decode_v11(enc_dict, dictionary=b"wrong dictionary")

    def test_parallel_equals_serial(self):
        if not v11.native_status().get("available"):
            self.skipTest("native accelerator not built")
        data = (CORPUS * 40)[:1500000]
        if len(data) < 1048577:
            self.skipTest("corpus too small for multi-block")
        serial, _ = v11.encode_v11(data)
        parallel, _ = v11.encode_v11(data, parallel=True, workers=4)
        self.assertEqual(serial, parallel)
        self.assertEqual(v11.decode_v11(parallel), data)


if __name__ == "__main__":
    unittest.main()
