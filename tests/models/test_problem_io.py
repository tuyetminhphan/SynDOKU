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


if __name__ == "__main__":
    unittest.main()
