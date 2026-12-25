"""Tests for molecule libraries and Problem JSON."""

import json
import tempfile
import unittest
from pathlib import Path

from syndoku.models.problem_builder import ProblemBuilder
from syndoku.models.problem_io import ProblemJSON


class TestProblemJSON(unittest.TestCase):
    def test_round_trip(self) -> None:
        problem = ProblemBuilder.from_strings(
            reactions=["2A>>B"],
            molecular_formulas={"hydrogen": "H2", "product": "H4"},
            rules={"identity": "[H:1][H:2]>>[H:1][H:2]"},
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.json"
            ProblemJSON.dump(
                problem,
                path,
                ground_truth={"A": "hydrogen", "B": "product"},
            )
            loaded, truth = ProblemJSON.load(path)
            raw = json.loads(path.read_text())

        self.assertNotIn("schema_version", raw)
        self.assertEqual(set(raw), {"network", "molecules", "rules", "ground_truth"})
        self.assertEqual(loaded.network.text(), ("2A>>B",))
        self.assertEqual(tuple(loaded.molecules), ("hydrogen", "product"))
        self.assertEqual(tuple(loaded.rules), ("identity",))
        self.assertEqual(truth, {"A": "hydrogen", "B": "product"})

    def test_network_is_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(
                json.dumps(
                    {
                        "molecules": [
                            {"id": "hydrogen", "formula": "H2"},
                            {"id": "product", "formula": "H4"},
                        ],
                        "rules": [],
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "network.reactions"):
                ProblemJSON.load(path)

    def test_fixed_assignment_round_trip(self) -> None:
        """Save fixed assignments and read them separately from ground truth."""
        problem = ProblemBuilder.from_strings(
            reactions=["A>>B"], molecular_formulas={"m1": "H2", "m2": "H2"}
        )
        fixed_assignment = {"A": "m2"}
        ground_truth = {"A": "m1", "B": "m2"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "problem.json"
            ProblemJSON.dump(
                problem,
                path,
                ground_truth=ground_truth,
                fixed_assignment=fixed_assignment,
            )
            loaded, truth, fixed = ProblemJSON.load_with_fixed_assignment(path)
            self.assertEqual(ProblemJSON.load(path), (loaded, truth))

        self.assertEqual(loaded, problem)
        self.assertEqual(truth, ground_truth)
        self.assertEqual(fixed, fixed_assignment)

    def test_loads_smiles_only_records(self) -> None:
        problem, _ = ProblemJSON.from_dict(
            {
                "network": {"reactions": ["A>>B"]},
                "molecules": [{"smiles": "C"}, {"smiles": "O"}],
            }
        )

        self.assertEqual(tuple(problem.molecules), ("C", "O"))
        self.assertEqual(
            [candidate.formula.to_hill() for candidate in problem.molecules.values()],
            ["CH4", "H2O"],
        )
        self.assertEqual(
            [candidate.smiles for candidate in problem.molecules.values()],
            ["C", "O"],
        )

    def test_loads_formula_only_records(self) -> None:
        problem, _ = ProblemJSON.from_dict(
            {
                "network": {"reactions": ["A>>B"]},
                "molecules": [{"formula": "H2"}, {"formula": "H4"}],
            }
        )

        self.assertEqual(tuple(problem.molecules), ("H2", "H4"))
        self.assertTrue(
            all(candidate.smiles is None for candidate in problem.molecules.values())
        )

    def test_loads_plain_smiles_or_formula_lists(self) -> None:
        smiles_problem, _ = ProblemJSON.from_dict(
            {
                "network": {"reactions": ["A>>B"]},
                "molecules": ["C", "O"],
            }
        )
        formula_problem, _ = ProblemJSON.from_dict(
            {
                "network": {"reactions": ["A>>B"]},
                "molecules": ["H2", "H4"],
            }
        )

        self.assertEqual(tuple(smiles_problem.molecules), ("C", "O"))
        self.assertEqual(tuple(formula_problem.molecules), ("H2", "H4"))


if __name__ == "__main__":
    unittest.main()
