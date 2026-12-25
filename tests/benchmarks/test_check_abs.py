"""Tests for :mod:`syndoku.benchmarks.check_abs`."""

import unittest
from unittest.mock import patch

from syndoku.benchmarks.check_abs import (
    _rxn_to_rsmi_from_ground_truth,
    check_all_abstract,
    check_atom_conservation_abstract,
    check_template_match_abstract,
    formula_assignment_from_abstract,
    smiles_assignment_from_abstract,
)
from syndoku.benchmarks.make_abs import AbstractedNetwork
from syndoku.chem.reaction import Reaction


class TestCheckAbstract(unittest.TestCase):
    """Test abstract-network validation wrappers."""

    def setUp(self) -> None:
        """Create a balanced in-memory abstract network."""
        self.network = AbstractedNetwork(
            spool=["[H][H]", "[H][H].[H][H]"],
            reactions=["2A>>B"],
            tpool={},
            ground_truth={"A": "[H][H]", "B": "[H][H].[H][H]"},
            mol_to_entity_label={},
        )

    def test_assignments_and_rsmi(self) -> None:
        """Build assignments and expand abstract stoichiometry."""
        self.assertEqual(
            smiles_assignment_from_abstract(self.network), self.network.ground_truth
        )
        formulas = formula_assignment_from_abstract(self.network)
        self.assertEqual(formulas["A"].to_hill(), "H2")
        rsmi = _rxn_to_rsmi_from_ground_truth(
            Reaction.parse("2A>>B"),
            self.network.ground_truth,
        )
        self.assertIn(">>", rsmi)
        with self.assertRaises(KeyError):
            _rxn_to_rsmi_from_ground_truth(Reaction.parse("A>>B"), {"A": "C"})

    def test_checks_and_combination(self) -> None:
        """Check balance and template wrapper branches."""
        result, failed = check_atom_conservation_abstract(self.network)
        key = next(iter(result))
        self.assertEqual(result, {key: True})
        self.assertEqual(failed, [])
        result, failed = check_template_match_abstract(self.network)
        template_key = next(iter(result))
        self.assertEqual(result, {template_key: None})
        self.assertEqual(failed, [])
        with patch(
            "syndoku.benchmarks.check_abs.check_template_match_abstract",
            return_value=({key: True}, []),
        ):
            combined = check_all_abstract(self.network)
        self.assertTrue(combined[key]["atom_balance"])
        self.assertTrue(combined[key]["template_match"])
        combined = check_all_abstract(self.network, do_template=False)
        self.assertNotIn("template_match", combined[key])


if __name__ == "__main__":
    unittest.main()
