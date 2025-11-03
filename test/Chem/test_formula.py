# test_hill.py
import unittest
from math import isclose
from dataclasses import FrozenInstanceError

# adjust if you used a different filename
from syndoku.Chem.formula import (
    HillFormula,
    _parse_formula_component,
    parse_hill,
    dbe,
)
from syndoku.Chem.elements import MONOISOTOPIC_MASSES


class TestParsingAndRendering(unittest.TestCase):
    def test_basic_parse_and_count(self):
        hf = HillFormula.parse("C6H6")
        self.assertEqual(hf.count("C"), 6)
        self.assertEqual(hf.count("H"), 6)
        self.assertEqual(hf.count("O"), 0)
        self.assertIsNone(hf.charge)
        self.assertEqual(hf.to_dict(), {"C": 6, "H": 6})
        self.assertEqual(hf.to_hill(), "C6H6")

    def test_ordering(self):
        hf = HillFormula.parse("C2H5Cl")
        self.assertEqual(hf.count("C"), 2)
        self.assertEqual(hf.count("H"), 5)
        self.assertEqual(hf.count("Cl"), 1)
        # Hill ordering when C present: C, H, then alphabetical others
        self.assertEqual(hf.to_hill(), "C2H5Cl")

    def test_parse_parentheses_and_nested_groups(self):
        hf = HillFormula.parse("Fe(NO3)3")
        # Fe:1, N:3, O:9
        self.assertEqual(hf.to_dict(), {"Fe": 1, "N": 3, "O": 9})
        self.assertEqual(hf.to_hill(), "FeN3O9")  # no C => alphabetical order: Fe N O

    def test_parse_dot_hydrate_and_merging(self):
        hf = HillFormula.parse("CoCl2.6H2O")
        # Co:1, Cl:2, H:12, O:6
        self.assertEqual(hf.count("Co"), 1)
        self.assertEqual(hf.count("Cl"), 2)
        self.assertEqual(hf.count("H"), 12)
        self.assertEqual(hf.count("O"), 6)
        # no carbon: alphabetical order
        self.assertEqual(hf.to_hill(), "Cl2CoH12O6")

    def test_trailing_charge_simple_and_numeric(self):
        # plus sign only
        hf = HillFormula.parse("NH4+")
        self.assertEqual(hf.count("N"), 1)
        self.assertEqual(hf.count("H"), 4)
        self.assertEqual(hf.charge, 1)
        self.assertEqual(hf.to_hill(), "H4N+")
        # negative numeric trailing
        hf2 = HillFormula.parse("SO4-2")
        self.assertEqual(hf2.count("S"), 1)
        self.assertEqual(hf2.count("O"), 4)
        self.assertEqual(hf2.charge, -2)
        # printed with -2
        self.assertTrue(hf2.to_hill().endswith("-2"))

    def test_fe2_plus_charge_and_counts(self):
        # Fe2+ is Fe count 2 and a +1 charge
        hf = HillFormula.parse("Fe2+")
        self.assertEqual(hf.count("Fe"), 2)
        self.assertEqual(hf.charge, 1)
        self.assertTrue(hf.to_hill().startswith("Fe2"))
        self.assertTrue(hf.to_hill().endswith("+"))

    def test_with_sorted_and_to_tuple(self):
        hf = HillFormula.parse("H2O")
        hf2 = hf.with_sorted()
        self.assertIsInstance(hf2, HillFormula)
        self.assertEqual(hf2.to_tuple(), (("H", 2), ("O", 1)))
        # ensure to_tuple sorts keys alphabetically when no C present
        self.assertEqual(hf2.to_hill(), "H2O")

    def test_to_hill_when_c_present(self):
        hf = HillFormula.parse("C2H6O")
        # C present => C then H then others alphabetically (O)
        self.assertEqual(hf.to_hill(), "C2H6O")


class TestMassAndEmpirical(unittest.TestCase):
    def test_monoisotopic_mass_known_elements(self):
        hf = HillFormula({"C": 1, "H": 4})
        mass = hf.monoisotopic_mass()
        expected = MONOISOTOPIC_MASSES["C"] * 1 + MONOISOTOPIC_MASSES["H"] * 4
        self.assertTrue(isclose(mass, expected, rel_tol=1e-12))

    def test_monoisotopic_mass_missing_element_raises_keyerror(self):
        hf = HillFormula({"Xx": 2})
        with self.assertRaises(KeyError):
            _ = hf.monoisotopic_mass()

    def test_monoisotopic_mass_with_fallback(self):
        hf = HillFormula({"Xx": 2, "H": 1})
        # fallback value used for unknown elements
        m = hf.monoisotopic_mass(fallback=10.5)
        expected = 10.5 * 2 + MONOISOTOPIC_MASSES["H"] * 1
        self.assertAlmostEqual(m, expected)

    def test_empirical_formula_reduces_by_gcd(self):
        hf = HillFormula({"C": 2, "H": 4})
        emp = hf.empirical_formula()
        # C2H4 -> CH2
        self.assertEqual(emp.elements, {"C": 1, "H": 2})
        self.assertEqual(emp.to_hill(), "CH2")

    def test_empirical_formula_empty_or_gcd_one(self):
        hf = HillFormula({}, charge=None)
        emp = hf.empirical_formula()
        self.assertEqual(emp.elements, {})
        # gcd 1 -> returns original object (or same counts)
        hf2 = HillFormula({"C": 3, "H": 7})
        emp2 = hf2.empirical_formula()
        self.assertEqual(emp2.elements, hf2.elements)


class TestDBEAndHydrocarbon(unittest.TestCase):
    def test_dbe_simple_cases(self):
        # C6H6 DBE = 1 + 6 - 6/2 = 4
        hf = HillFormula.parse("C6H6")
        self.assertEqual(dbe(hf), 4)
        self.assertEqual(hf.dbe, 4)
        # C6H6Cl2: X = 2 halogens -> DBE = 1 + 6 -3 -1 = 3
        hf2 = HillFormula.parse("C6H6Cl2")
        self.assertEqual(dbe(hf2), 3)

    def test_is_hydrocarbon(self):
        self.assertTrue(HillFormula.parse("C2H6").is_hydrocarbon())
        self.assertFalse(HillFormula.parse("C2H5O").is_hydrocarbon())


class TestParseComponentErrors(unittest.TestCase):
    def test_empty_component_returns_empty_dict(self):
        self.assertEqual(_parse_formula_component(""), {})

    def test_unexpected_standalone_multiplier_raises(self):
        with self.assertRaisesRegex(ValueError, "Unexpected standalone multiplier '2'"):
            _parse_formula_component("2H")  # starts with number -> stray multiplier

    def test_unbalanced_parentheses_and_unmatched_close(self):
        with self.assertRaisesRegex(ValueError, "Unbalanced parentheses"):
            _parse_formula_component("(NH4")  # missing ')', stack != 1 at end
        with self.assertRaisesRegex(ValueError, "Unmatched '\\)'"):
            _parse_formula_component("NH)4")  # unmatched close parenthesis

    def test_component_simple_fallback_invalid_raises(self):
        # tokens will be empty for a string like 'abc' => fallback regex fails => ValueError
        with self.assertRaisesRegex(ValueError, "Cannot parse formula component"):
            _parse_formula_component("abc")

    def test_parse_empty_string_raises_valueerror_top_level(self):
        with self.assertRaisesRegex(ValueError, "Empty formula string"):
            HillFormula.parse("   ")

    def test_parse_invalid_component_in_full_parse(self):
        # when a part cannot be parsed, parse should raise
        with self.assertRaisesRegex(ValueError, "Cannot parse formula component"):
            HillFormula.parse("abc.def")

    # def test_stray_multiplier_in_full_parse(self):
    #     with self.assertRaisesRegex(ValueError, "Unexpected standalone multiplier '2'"):
    #         HillFormula.parse("2H.O")  # the component "2H" should trigger the stray multiplier error


class TestUtilitiesAndImmutability(unittest.TestCase):
    def test_count_to_dict_to_tuple(self):
        hf = HillFormula.parse("C2H4O2")
        self.assertEqual(hf.count("C"), 2)
        d = hf.to_dict()
        # modifying the returned dict should not change original hv elements
        d["C"] = 99
        self.assertEqual(hf.count("C"), 2)
        tup = hf.to_tuple()
        # ensure tuple sorted by keys (C,H,O)
        self.assertIn(("C", 2), tup)
        self.assertIn(("H", 4), tup)

    def test_immutability_of_dataclass(self):
        hf = HillFormula({"C": 1})
        with self.assertRaises(FrozenInstanceError):
            hf.elements = {"H": 1}

    def test_parse_hill_wrapper(self):
        self.assertEqual(parse_hill("H2O").to_hill(), "H2O")


if __name__ == "__main__":
    unittest.main()
