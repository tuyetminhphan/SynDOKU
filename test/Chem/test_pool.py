import unittest
from syndoku.Chem.pool import FormulaPool
from syndoku.Chem.formula import HillFormula, parse_hill


class TestPoolParse(unittest.TestCase):
    def test_parse_from_iterable_of_strings(self):
        items = ["C2H2", "C2H4", "H2"]
        p = FormulaPool.parse(items)

        # keys are the formula strings and values round-trip to the same Hill string
        self.assertEqual(set(p.keys()), set(items))
        for k in items:
            self.assertIn(k, p)
            self.assertEqual(p[k].to_hill(), k)

    def test_parse_from_mapping_mixed(self):
        # mapping with a string value and a HillFormula value
        hf = HillFormula(elements={"H": 2}, charge=None)
        mapping = {"A": "C2H2", "B": hf}
        p = FormulaPool.parse(mapping)

        self.assertIn("A", p)
        self.assertIn("B", p)
        self.assertEqual(p["A"].to_hill(), "C2H2")
        # object stored for B should be the same instance we provided
        self.assertIs(p["B"], hf)
        self.assertEqual(p["B"].to_hill(), hf.to_hill())

    def test_parse_from_iterable_of_hillformula_objects(self):
        hf1 = parse_hill("C2H2")
        hf2 = parse_hill("C2H4")
        hf3 = HillFormula(elements={"H": 2}, charge=None)  # bare constructor case
        hf4 = parse_hill("H2O")

        items = [hf1, hf2, hf3, hf4]
        p = FormulaPool.parse(items)

        expected_keys = {hf1.to_hill(), hf2.to_hill(), hf3.to_hill(), hf4.to_hill()}
        self.assertEqual(set(p.keys()), expected_keys)

        # The values for hf1/hf2/hf3/hf4 should be the same objects provided
        self.assertIs(p[hf1.to_hill()], hf1)
        self.assertIs(p[hf2.to_hill()], hf2)
        self.assertIs(p[hf3.to_hill()], hf3)
        self.assertIs(p[hf4.to_hill()], hf4)

    def test_parse_from_name_formula_pairs(self):
        pair_list = [("X", "C2H2"), ("Y", parse_hill("C2H4"))]
        p = FormulaPool.parse(pair_list)

        self.assertIn("X", p)
        self.assertIn("Y", p)
        self.assertEqual(p["X"].to_hill(), "C2H2")
        self.assertEqual(p["Y"].to_hill(), "C2H4")

    def test_init_strict_type_error(self):
        # Pool.__init__ should require HillFormula values; passing strings should raise
        with self.assertRaises(TypeError):
            FormulaPool({"A": "C6H6"})

    def test_parse_invalid_iterable_entry_raises(self):
        # an integer in the iterable is invalid
        with self.assertRaises(TypeError):
            FormulaPool.parse([123, "C2H2"])

    def test_parse_empty_iterable_returns_empty_pool(self):
        p = FormulaPool.parse([])
        self.assertIsInstance(p, FormulaPool)
        self.assertEqual(len(p), 0)


if __name__ == "__main__":
    unittest.main()
