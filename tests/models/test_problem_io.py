"""Tests for molecule libraries and versioned Problem JSON."""

import json
import tempfile
import unittest
from pathlib import Path

from syndoku.models.problem_builder import ProblemBuilder
from syndoku.models.problem_io import ProblemJSON


class TestProblemJSON(unittest.TestCase):
    def test_version_two_round_trip(self) -> None:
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

        self.assertEqual(raw["schema_version"], 2)
        self.assertEqual(loaded.network.text(), ("2A>>B",))
        self.assertEqual(tuple(loaded.molecules), ("hydrogen", "product"))
        self.assertEqual(tuple(loaded.rules), ("identity",))
        self.assertEqual(truth, {"A": "hydrogen", "B": "product"})

    def test_legacy_schema_remains_readable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.json"
            path.write_text(
                json.dumps(
                    {
                        "reactions": ["2A>>B"],
                        "fpool": ["H2", "H4"],
                        "tpool": {},
                    }
                )
            )
            problem, truth = ProblemJSON.load(path)

        self.assertEqual(problem.entities, ("A", "B"))
        self.assertEqual(tuple(problem.molecules), ("H2", "H4"))
        self.assertIsNone(truth)


if __name__ == "__main__":
    unittest.main()
