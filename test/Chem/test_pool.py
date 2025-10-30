import os
import shutil
import sys
import unittest
from tempfile import TemporaryDirectory
from syndoku.Chem.pool import Pool
from syndoku.Chem.formula import HillFormula, parse_hill

class PoolTests(unittest.TestCase):

    def setUp(self):
        # create a temporary package directory and write formula.py and pool.py
        self.temp_dir = TemporaryDirectory()


    def tearDown(self):
        """
        Clean up the test environment by removing the temporary save directory.
        """
        self.temp_dir.cleanup()

    def test_empty_pool_repr_and_bool(self):
        p = self.Pool()
        # empty dict-like
        self.assertEqual(len(p), 0)
        self.assertFalse(bool(p))
        # __repr__ for empty pool should be exactly Pool({}) because items -> ""
        self.assertEqual(repr(p), "Pool({})")

    def test_init_with_string_values_parsed(self):
        mapping = {"a": "alpha", "b": "beta"}
        p = self.Pool(mapping)
        # both keys present
        self.assertIn("a", p)
        self.assertIn("b", p)
        # values should be HillFormula instances created by parse_hill
        self.assertIsInstance(p["a"], self.HillFormula)
        self.assertIsInstance(p["b"], self.HillFormula)
        # to_hill returns original string passed to parse_hill (because our stub does)
        self.assertEqual(p["a"].to_hill(), "alpha")
        self.assertEqual(p["b"].to_hill(), "beta")

    def test_init_with_hillformula_instances_preserves_identity(self):
        hf = self.HillFormula("special")
        mapping = {"c": hf}
        p = self.Pool(mapping)
        # Should store the exact same object reference (no re-parsing)
        self.assertIs(p["c"], hf)
        self.assertEqual(p["c"].to_hill(), "special")

    def test_init_with_non_str_like_values_and_bytes(self):
        # integers/objects are passed through str() before parse_hill
        mapping = {"i": 123, "b": b"bytes"}
        p = self.Pool(mapping)
        # parse_hill receives str(123) -> "123" and str(b"bytes") -> "b'bytes'"
        self.assertEqual(p["i"].to_hill(), "123")
        self.assertEqual(p["b"].to_hill(), "b'bytes'")

    def test_repr_contains_items_in_insertion_order_and_uses_to_hill(self):
        # insertion order must be preserved for the dict iteration
        mapping = {"x": self.HillFormula("Xval"), "y": "ytext"}
        p = self.Pool(mapping)
        # construct expected repr manually
        expected = f"Pool({{x={p['x'].to_hill()}, y={p['y'].to_hill()}}})"
        self.assertEqual(repr(p), expected)

    def test_pool_behaves_like_dict_mutations(self):
        p = self.Pool()
        # set item using HillFormula instance
        p["k"] = self.HillFormula("kval")
        self.assertEqual(p["k"].to_hill(), "kval")
        # set item using parse_hill result
        p["m"] = self.parse_hill("mval")
        self.assertEqual(p["m"].to_hill(), "mval")
        # pop works
        popped = p.pop("k")
        self.assertIsInstance(popped, self.HillFormula)
        self.assertNotIn("k", p)
        # update with a dict of raw strings should parse them when using Pool constructor
        p2 = self.Pool({"z": "zv"})
        self.assertEqual(p2["z"].to_hill(), "zv")


if __name__ == "__main__":
    unittest.main()