"""Tests for :mod:`syndoku.benchmarks.check_problem`."""

import unittest
from unittest.mock import patch

from syndoku.benchmarks.check_problem import (
    _reaction_key,
    _rxn_to_rsmi_from_smiles_assignment,
    check_all_problem,
    check_atom_conservation_problem,
    check_template_match_problem,
    formula_assignment_from_smiles,
)
from syndoku.chem.reaction import Reaction
from syndoku.models.problem import Problem


class TestCheckProblem(unittest.TestCase):
    """Test atom and mocked template validation for concrete assignments."""

    def setUp(self) -> None:
        """Create a balanced hydrogen problem."""
        self.problem = Problem.parse(
            reactions=["2A>>B"],
            fpool=["H2", "H4"],
            tpool={},
            detect_symmetry=False,
        )
        self.smiles = {"A": "[H][H]", "B": "[H][H].[H][H]"}

    def test_formula_and_rsmi_helpers(self) -> None:
        """Convert structures, expand coefficients, and validate key options."""
        formulas = formula_assignment_from_smiles(self.smiles)
        self.assertEqual(formulas["A"].to_hill(), "H2")
        reaction = Reaction.parse("2A>>B")
        rsmi = _rxn_to_rsmi_from_smiles_assignment(reaction, self.smiles)
        self.assertEqual(rsmi.count("[H][H]"), 4)
        self.assertEqual(_reaction_key(reaction), "2A>>B")
        self.assertEqual(
            _reaction_key(reaction, return_rsmi=True, smiles_assignment=self.smiles),
            rsmi,
        )
        with self.assertRaises(ValueError):
            _reaction_key(reaction, return_rsmi=True)
        with self.assertRaises(KeyError):
            _rxn_to_rsmi_from_smiles_assignment(reaction, {"A": "[H][H]"})

    def test_atom_and_template_checks(self) -> None:
        """Report balance, absent templates, failures, and combined results."""
        formulas = formula_assignment_from_smiles(self.smiles)
        result, failed = check_atom_conservation_problem(
            self.problem,
            formula_assignment=formulas,
        )
        self.assertEqual(result, {"2A>>B": True})
        self.assertEqual(failed, [])
        result, failed = check_template_match_problem(
            self.problem,
            smiles_assignment=self.smiles,
            map_rxn2temp={},
        )
        self.assertEqual(result, {"2A>>B": None})
        self.assertEqual(failed, [])

        templates = {"2A>>B": [object()]}
        with patch(
            "syndoku.benchmarks.check_problem.TemplateValidation.check",
            return_value=False,
        ) as check:
            result, failed = check_template_match_problem(
                self.problem,
                smiles_assignment=self.smiles,
                map_rxn2temp=templates,
                explicit_h=True,
                implicit_temp=False,
                custom=True,
            )
        self.assertEqual(result, {"2A>>B": False})
        self.assertEqual(failed, ["2A>>B"])
        self.assertTrue(check.call_args.kwargs["explicit_h"])
        self.assertFalse(check.call_args.kwargs["implicit_temp"])

        combined = check_all_problem(
            self.problem,
            smiles_assignment=self.smiles,
            formula_assignment=formulas,
            do_template=False,
        )
        self.assertEqual(combined["2A>>B"], {"atom_balance": True})
        with patch(
            "syndoku.benchmarks.check_problem.check_template_match_problem",
            return_value=({"2A>>B": True}, []),
        ):
            combined = check_all_problem(
                self.problem,
                smiles_assignment=self.smiles,
            )
        self.assertTrue(combined["2A>>B"]["template_match"])


if __name__ == "__main__":
    unittest.main()
