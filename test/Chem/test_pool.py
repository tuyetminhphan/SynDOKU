import os
import shutil
import sys
import unittest
from tempfile import TemporaryDirectory
from syndoku.Chem.pool import Pool
from syndoku.Chem.formula import HillFormula, parse_hill


class PoolTests(unittest.TestCase):

    def test_empty_pool(self):
        p = Pool()
        # empty dict-like
        self.assertEqual(len(p), 0)
        self.assertFalse(bool(p))
        # __repr__ for empty pool should be exactly Pool({}) because items -> ""
        self.assertEqual(repr(p), "Pool({})")

    def test_pool_with_mapping(self):
        mapping = {"A": "C6H6", "B": "C2H2"}
        p = Pool(mapping)
        # both keys present
        self.assertIn("A", p)
        self.assertIn("B", p)
        # values should be HillFormula instances created by parse_hill
        self.assertIsInstance(p["A"], HillFormula)
        self.assertIsInstance(p["B"], HillFormula)
        # to_hill returns original string passed to parse_hill (because our stub does)
        self.assertEqual(p["A"].to_hill(), "C6H6")
        self.assertEqual(p["B"].to_hill(), "C2H2")
        # repr should show the mapping
        self.assertEqual(repr(p), "Pool({A=C6H6, B=C2H2})")


if __name__ == "__main__":
    unittest.main()
