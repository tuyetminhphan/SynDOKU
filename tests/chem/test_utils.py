"""Tests for :mod:`syndoku.chem.utils`."""

import unittest
from types import SimpleNamespace

from syndoku.chem.utils import (
    add_formula,
    add_formulas,
    add_formulas_from_smiles,
    canonicalize_many,
    canonicalize_smiles,
    clean_smiles,
    counts_from_formula,
    counts_to_key,
    dominates,
    element_counts,
    element_counts_from_smiles,
    equal,
    exact_mass,
    extract_rule_smirks,
    formula_from_smiles,
    formulas_equal,
    formulas_equal_from_smiles,
    is_concrete,
    mol_from_smiles,
    parse_formula,
    scale_counts,
    scale_formula,
    side_counter,
    side_equiv,
    side_to_tuple,
    standardize_rsmi,
    subtract_formula,
)


class TestChemUtils(unittest.TestCase):
    """Exercise formula arithmetic and structure normalization utilities."""

    def test_formula_arithmetic(self) -> None:
        """Parse, scale, add, subtract, and compare formula representations."""
        water = parse_formula("H2O")
        self.assertEqual(element_counts(water), {"H": 2, "O": 1})
        self.assertEqual(counts_from_formula("H2O"), {"H": 2, "O": 1})
        self.assertEqual(counts_to_key({"O": 1, "H": 2}, ["H", "O"]), (2, 1))
        self.assertEqual(scale_counts({"H": 2}, 2), {"H": 4})
        self.assertEqual(scale_formula(water, 2), {"H": 4, "O": 2})
        self.assertTrue(dominates({"H": 4, "O": 2}, water))
        self.assertFalse(dominates({"H": 2}, water))
        self.assertTrue(equal(parse_formula("OH2"), water))
        self.assertEqual(
            add_formula(parse_formula("H2"), parse_formula("O")), {"H": 2, "O": 1}
        )
        self.assertEqual(
            add_formulas([parse_formula("H2"), parse_formula("O")]), {"H": 2, "O": 1}
        )
        self.assertTrue(
            formulas_equal([parse_formula("H2"), parse_formula("O")], [water])
        )
        self.assertEqual(subtract_formula(water, parse_formula("H2")), {"O": 1})
        self.assertIsNone(subtract_formula(parse_formula("H2"), water))

    def test_smiles_cleaning_and_properties(self) -> None:
        """Clean, parse, canonicalize, and calculate structure properties."""
        self.assertEqual(clean_smiles(" 'CO' "), "CO")
        self.assertEqual(clean_smiles(None), "None")
        self.assertIsNotNone(mol_from_smiles("CO"))
        with self.assertRaises(ValueError):
            mol_from_smiles("[[")
        self.assertEqual(canonicalize_smiles("[[", strict=False), "[[")
        self.assertEqual(canonicalize_smiles("OC"), "CO")
        self.assertEqual(canonicalize_many(["OC", "C"]), ("CO", "C"))
        self.assertGreater(exact_mass("O"), 18)
        self.assertEqual(formula_from_smiles("O").to_hill(), "H2O")
        self.assertEqual(element_counts_from_smiles("O"), {"H": 2, "O": 1})
        self.assertEqual(
            add_formulas_from_smiles(["[H][H]", "O"]),
            {"H": 4, "O": 1},
        )
        self.assertTrue(
            formulas_equal_from_smiles(["[H][H]", "O"], ["[H]O[H]", "[H][H]"])
        )
        self.assertTrue(is_concrete("CO"))
        self.assertFalse(is_concrete("__UNKNOWN__"))

    def test_reaction_and_rule_helpers(self) -> None:
        """Standardize reactions, extract templates, and compare sides."""
        standardized = standardize_rsmi("[CH3:1][OH:2]>>[CH2:1]=[O:2]")
        self.assertIn(">>", standardized)
        self.assertNotIn(":1", standardized)
        with self.assertRaises(ValueError):
            standardize_rsmi("CO")
        self.assertEqual(extract_rule_smirks("C>>N"), "C>>N")
        with self.assertRaises(TypeError):
            extract_rule_smirks(SimpleNamespace(rule="C>>N"))
        self.assertEqual(
            extract_rule_smirks(SimpleNamespace(smirks=lambda: "C>>N")),
            "C>>N",
        )
        with self.assertRaises(TypeError):
            extract_rule_smirks(object())
        self.assertEqual(side_to_tuple("OC.C"), ("CO", "C"))
        self.assertEqual(side_counter("C.C"), {"C": 2})
        self.assertTrue(side_equiv("OC.C", "C.CO"))
        self.assertFalse(side_equiv("C", "N"))


if __name__ == "__main__":
    unittest.main()
