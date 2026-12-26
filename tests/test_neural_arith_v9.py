"""v0.11.0: unified v9 (fused-token decode symbolization,
inheritance integration, immune-memory dictionary at fabric level)."""
import glob
import os
import random
import unittest

from mca_x.store import Store
from mca_x.util import ValidationError
from mca_x.mxmf import MemoryFabric, codecs
from mca_x.mxmf import neural_arith8 as v8
from mca_x.mxmf import neural_arith9 as v9

DOCS = [open(p, "rb").read() for p in sorted(glob.glob("docs/*.md"))]
CORPUS = b"\n".join(DOCS)


class FusedTokenTests(unittest.TestCase):
    def test_round_trip_all_modes_edge_cases(self):
        rnd = random.Random(7)
        cases = [b"", b"a", b"\x00" * 1000, b"hello world " * 50,
                 CORPUS[:8192], CORPUS[:65536], bytes(range(256)) * 40,
                 bytes(rnd.randrange(256) for _ in range(30000)),
                 b"\xf2" * 5000]
        for data in cases:
            for mode in ("unified", "bwt", "lzp-bwt", "lz"):
                enc, params = v9.encode_v9(data, mode=mode,
                                           force_reference=True)
                self.assertEqual(
                    v9.decode_v9(enc, force_reference=True), data,
                    (len(data), mode))
                self.assertEqual(params["format_version"], 9)

    def test_native_bit_exact_with_reference(self):
        if not v9.native_status().get("available"):
            self.skipTest("native accelerator not built")
        for data in (CORPUS[:8192], CORPUS[:65536]):
            for mode in ("unified", "bwt", "lzp-bwt", "lz"):
                enc, _ = v9.encode_v9(data, mode=mode)
                enc_ref, _ = v9.encode_v9(data, mode=mode,
                                          force_reference=True)
                self.assertEqual(enc, enc_ref, mode)
                self.assertEqual(v9.decode_v9(enc), data)

    def test_native_jump_walk_remainder_sizes(self):
        # v0.13.0 decoder: 4-step LF jump walk + remainder steps;
        # exercise chain lengths mod 4 and tiny inputs natively.
        if not v9.native_status().get("available"):
            self.skipTest("native accelerator not built")
        for n in (1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 65, 100,
                  1000, 4097, 65537):
            data = (CORPUS * 3)[:n]
            enc, _ = v9.encode_v9(data, mode="bwt")
            self.assertEqual(v9.decode_v9(enc), data, n)

    def test_legacy_v8_stream_decodes_via_codec(self):
        data = CORPUS[:16384]
        enc, _ = v8.encode_v8(data)
        self.assertEqual(codecs.get_codec("neural-arith").decode(enc),
                         data)

    def test_corruption_refused(self):
        enc, _ = v9.encode_v9(CORPUS[:16384], force_reference=True)
        bad = bytearray(enc)
        bad[len(bad) // 2] ^= 0xFF
        with self.assertRaises(ValidationError):
            v9.decode_v9(bytes(bad), force_reference=True)

    def test_parallel_equals_serial_without_inheritance(self):
        if not v9.native_status().get("available"):
            self.skipTest("native accelerator not built (multi-MB reference encode is minutes-scale; parallel framing covered in native-parity job)")
        data = CORPUS * 30  # > 1 MiB, multiple blocks
        if len(data) <= 1048576:
            self.skipTest("corpus too small for multi-block")
        serial, _ = v9.encode_v9(data, inherit=False)
        parallel, _ = v9.encode_v9(data, inherit=False, parallel=True)
        self.assertEqual(serial, parallel)
        self.assertEqual(v9.decode_v9(parallel), data)


class InheritanceTests(unittest.TestCase):
    def test_genes_chain_across_blocks(self):
        genes = None
        for i in range(3):
            chunk = CORPUS[i * 65536:(i + 1) * 65536]
            if len(chunk) < 65536:
                break
            enc, params = v9.encode_v9(chunk, genes=genes)
            genes = params["genes"]
            self.assertIsNotNone(genes)
            self.assertEqual(v9.decode_v9(enc), chunk)

    def test_inherited_not_worse_than_cold_by_selection(self):
        chunk = CORPUS[:65536]
        _, params = v9.encode_v9(chunk)
        inherited, _ = v9.encode_v9(chunk, genes=params["genes"])
        cold, _ = v9.encode_v9(chunk, inherit=False)
        # selection by measured bits: inherited candidate can only
        # win when its estimate beats cold; allow small slack
        self.assertLessEqual(len(inherited), len(cold) + 64)

    def test_decoder_needs_no_genes(self):
        _, params = v9.encode_v9(CORPUS[:65536])
        enc, _ = v9.encode_v9(CORPUS[65536:131072],
                              genes=params["genes"])
        self.assertEqual(v9.decode_v9(enc), CORPUS[65536:131072])


class DictionaryCodecTests(unittest.TestCase):
    def setUp(self):
        self.dictionary = CORPUS[:32768]
        self.data = CORPUS[32768:32768 + 8192]

    def test_dict_round_trip_and_header(self):
        enc, params = v9.encode_v9(
            self.data, mode="dict", dictionary=self.dictionary,
            dictionary_version=3)
        self.assertEqual(params["dictionary_id"],
                         v9.dictionary_id(self.dictionary))
        self.assertEqual(params["dictionary_version"], 3)
        self.assertEqual(v9.decode_v9(
            enc, dictionary=self.dictionary, dictionary_version=3),
            self.data)

    def test_missing_dictionary_refused(self):
        enc, _ = v9.encode_v9(self.data, mode="dict",
                              dictionary=self.dictionary,
                              dictionary_version=1)
        with self.assertRaises(ValidationError):
            v9.decode_v9(enc)

    def test_mismatched_dictionary_refused(self):
        enc, _ = v9.encode_v9(self.data, mode="dict",
                              dictionary=self.dictionary,
                              dictionary_version=1)
        with self.assertRaises(ValidationError):
            v9.decode_v9(enc, dictionary=b"other dictionary bytes",
                          dictionary_version=1)
        with self.assertRaises(ValidationError):
            v9.decode_v9(enc, dictionary=self.dictionary,
                          dictionary_version=2)

    def test_dict_mode_requires_dictionary(self):
        with self.assertRaises(ValidationError):
            v9.encode_v9(self.data, mode="dict")


class FabricDictionaryTests(unittest.TestCase):
    def setUp(self):
        self.store = Store(":memory:")
        self.store.seed_domains()
        self.fabric = MemoryFabric(self.store)
        for d in DOCS[:10]:
            self.fabric.put(d, tenant="a",
                            domain_id="general_knowledge",
                            epistemic_status="OBSERVED")

    def test_train_and_primed_round_trip(self):
        report = self.fabric.train_dictionary("a", max_bytes=65536)
        self.assertGreater(report["size"], 0)
        self.assertGreater(report["entries"], 0)
        held = DOCS[10]
        obj = self.fabric.put(held, tenant="a", use_dictionary=True)
        self.assertEqual(
            self.fabric.get(obj["object_id"], "a")["data"], held)

    def test_tenant_isolation(self):
        self.fabric.train_dictionary("a", max_bytes=32768)
        self.assertIsNone(self.fabric.get_dictionary("b"))
        self.assertEqual(
            self.fabric.dictionary_report("b")["versions"], [])
        obj = self.fabric.put(DOCS[10], tenant="a",
                              use_dictionary=True)
        if obj["compression"]["params"].get("dictionary_id"):
            with self.assertRaises(Exception):
                self.fabric.get(obj["object_id"], "b")

    def test_prune_apoptosis_new_version_old_still_decodes(self):
        self.fabric.train_dictionary("a", max_bytes=65536)
        obj = self.fabric.put(DOCS[10], tenant="a",
                              use_dictionary=True)
        pruned = self.fabric.prune_dictionary("a", max_bytes=8192)
        self.assertEqual(pruned["version"], 2)
        self.assertLessEqual(pruned["size"], 8192)
        self.assertEqual(
            self.fabric.get(obj["object_id"], "a")["data"], DOCS[10])

    def test_missing_dictionary_version_refused(self):
        self.fabric.train_dictionary("a", max_bytes=65536)
        obj = self.fabric.put(DOCS[10], tenant="a",
                              use_dictionary=True)
        if not obj["compression"]["params"].get("dictionary_id"):
            self.skipTest("dictionary path not chosen for this object")
        self.fabric.conn.execute(
            "DELETE FROM mxmf_dictionaries WHERE tenant_id='a'")
        self.fabric.conn.commit()
        with self.assertRaises(ValidationError):
            self.fabric.get(obj["object_id"], "a")

    def test_consolidate_trains_dictionary(self):
        result = self.fabric.consolidate("a", train_dictionary=True)
        self.assertIsNotNone(result["dictionary"])
        self.assertGreater(result["dictionary"]["size"], 0)

    def test_rollback_drops_dictionary_tables(self):
        self.fabric.train_dictionary("a", max_bytes=32768)
        self.fabric.rollback()
        rows = self.fabric.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name LIKE 'mxmf_dictionary%'").fetchall()
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
