"""Tests for candidate library construction."""

import unittest

from syndoku.chem.formula import parse_hill
from syndoku.models import MoleculeLibrary


class TestMoleculeLibrary(unittest.TestCase):
    def test_formula_inputs_preserve_ids_and_input_order(self) -> None:
        water = parse_hill("H2O")
        formulas = [("named", "H4"), "H2", water, ("named", "H2")]
        library = MoleculeLibrary.from_formulas(iter(formulas))

        self.assertEqual(tuple(library), ("named", "H2", "H2O"))
        self.assertEqual(library["named"].formula.to_hill(), "H2")
        self.assertIs(library["H2O"].formula, water)

        named = MoleculeLibrary.from_formulas({"water": water, "oxygen": "O2"})
        self.assertEqual(tuple(named), ("water", "oxygen"))
        self.assertIs(named["water"].formula, water)
        self.assertEqual(named["oxygen"].formula.to_hill(), "O2")

    def test_invalid_and_empty_formula_inputs(self) -> None:
        self.assertEqual(len(MoleculeLibrary.from_formulas([])), 0)
        with self.assertRaises(TypeError):
            MoleculeLibrary.from_formulas([123, "H2"])

    def test_smiles_preserve_isomers_and_strict_mode(self) -> None:
        structures = ["OCC", "CCO", "COC", "[Na+].[Na+]", "not_smiles"]
        library = MoleculeLibrary.from_smiles(structures, strict=False)

        self.assertEqual(tuple(library), ("CCO", "COC", "[Na+].[Na+]"))
        self.assertEqual(dict(library.structures), {smiles: smiles for smiles in library})
        self.assertEqual(library["CCO"].formula, library["COC"].formula)
        self.assertEqual(library["[Na+].[Na+]"].formula.charge, 2)
        with self.assertRaises(ValueError):
            MoleculeLibrary.from_smiles(structures)
