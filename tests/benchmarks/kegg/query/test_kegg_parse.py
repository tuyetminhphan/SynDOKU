"""Tests for :mod:`syndoku.benchmarks.kegg.query.kegg_parse`."""

import unittest
from unittest.mock import patch

from rdkit import Chem

from syndoku.benchmarks.kegg.query.kegg_parse import (
    KEGGEquation,
    add_explicit_h_to_rsmi,
    add_explicit_h_to_smiles,
    expand_stoichiometry,
    get_compound_ids_from_equations,
    get_compound_ids_from_text,
    molblock_to_smiles,
    normalize_module_id,
    parse_equation,
    parse_kegg_field_blocks,
    parse_side,
    reaction_smiles_from_equation,
)


class TestKEGGParsing(unittest.TestCase):
    """Exercise KEGG flat-file, equation, molecule, and RSMI helpers."""

    def test_flat_file_and_identifier_parsing(self) -> None:
        """Parse repeated fields, continuations, and embedded identifiers."""
        text = "MODULE     M00001 first\n            continued\nNAME       x\nMODULE     M00002"
        self.assertEqual(
            parse_kegg_field_blocks(text, "MODULE"),
            ["M00001 first continued", "M00002"],
        )
        self.assertEqual(normalize_module_id("hsa_M00001"), "M00001")
        self.assertIsNone(normalize_module_id("none"))
        self.assertEqual(
            get_compound_ids_from_text("C00002 C00001 C00002"),
            ["C00001", "C00002"],
        )

    def test_equation_directions_and_errors(self) -> None:
        """Handle reversible, forward, and reverse KEGG arrows."""
        reversible = parse_equation("2 C00001 + C00002 <=> C00003")
        self.assertTrue(reversible.reversible)
        self.assertEqual(reversible.reactants[0], ("C00001", 2))
        self.assertEqual(
            parse_equation("C00001 => C00002").products,
            [("C00002", 1)],
        )
        self.assertEqual(
            parse_equation("C00001 <= C00002").reactants,
            [("C00002", 1)],
        )
        self.assertEqual(parse_side(""), [])
        with self.assertRaises(ValueError):
            parse_side("ATP")
        with self.assertRaises(ValueError):
            parse_equation("C00001 C00002")

    def test_compound_collection_and_stoichiometry(self) -> None:
        """Collect identifiers while skipping absent equations."""
        ids, equations = get_compound_ids_from_equations(
            {
                "R1": "2 C00002 => C00001",
                "R2": None,
            }
        )
        self.assertEqual(ids, ["C00001", "C00002"])
        self.assertEqual(list(equations), ["R1"])
        self.assertEqual(
            expand_stoichiometry([("C00001", 2), ("C00002", 1)]),
            ["C00001", "C00001", "C00002"],
        )

    def test_molblock_and_explicit_hydrogens(self) -> None:
        """Convert valid structures and reject invalid structures."""
        molblock = Chem.MolToMolBlock(Chem.MolFromSmiles("CO"))
        self.assertEqual(molblock_to_smiles(molblock), "CO")
        self.assertIsNone(molblock_to_smiles(None))
        with patch(
            "syndoku.benchmarks.kegg.query.kegg_parse.Chem.MolFromMolBlock",
            return_value=None,
        ):
            self.assertIsNone(molblock_to_smiles("bad"))
        explicit = add_explicit_h_to_smiles("O")
        self.assertIn("[H]", explicit)
        self.assertIn(">>", add_explicit_h_to_rsmi("O>>O"))
        self.assertEqual(add_explicit_h_to_rsmi(">>"), ">>")
        with self.assertRaises(ValueError):
            add_explicit_h_to_smiles("not-smiles")
        with self.assertRaises(ValueError):
            add_explicit_h_to_rsmi("O")

    def test_reaction_smiles_and_missing_compounds(self) -> None:
        """Build RSMI and report missing structures on each side."""
        equation = KEGGEquation(
            reactants=[("C00001", 2), ("C00002", 1)],
            products=[("C00003", 1), ("C00004", 1)],
            reversible=False,
        )
        rsmi, missing = reaction_smiles_from_equation(
            equation,
            {
                "C00001": {"smiles": "O"},
                "C00003": {"smiles": "CO"},
            },
            explicit_h=False,
        )
        self.assertEqual(rsmi, "O.O>>CO")
        self.assertEqual(missing["reactants"], ["C00002"])
        self.assertEqual(missing["products"], ["C00004"])
        explicit, missing = reaction_smiles_from_equation(
            parse_equation("C00001 => C00003"),
            {
                "C00001": {"smiles": "O"},
                "C00003": {"smiles": "CO"},
            },
        )
        self.assertIn("[H]", explicit)
        self.assertEqual(missing, {"reactants": [], "products": []})


if __name__ == "__main__":
    unittest.main()
