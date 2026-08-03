"""Tests for :mod:`syndoku.benchmarks.load_data`."""

import json
import tempfile
import unittest
from pathlib import Path

from syndoku.benchmarks.load_data import from_abstract, from_json
from syndoku.benchmarks.make_abs import abstract_reactions


class TestLoadData(unittest.TestCase):
    """Test single/multiple-example loading and abstract conversion."""

    def test_from_json_selection_and_errors(self) -> None:
        """Select examples and validate required fields."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "examples.json"
            path.write_text(
                json.dumps(
                    {
                        "examples": [
                            {
                                "id": "a",
                                "network": {"reactions": ["A>>A"]},
                                "molecules": [{"id": "H2", "formula": "H2"}],
                                "rules": [],
                            },
                            {
                                "id": "b",
                                "network": {"reactions": ["A>>A"]},
                                "molecules": [{"id": "H2", "formula": "H2"}],
                                "rules": [],
                            },
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                from_json(str(path), detect_symmetry=False)
            problem, truth = from_json(str(path), "b", detect_symmetry=False)
            self.assertEqual(problem.entities, ("A",))
            self.assertIsNone(truth)
            with self.assertRaises(KeyError):
                from_json(str(path), "missing", detect_symmetry=False)

            path.write_text(json.dumps({"molecules": [{"id": "H2", "formula": "H2"}]}))
            with self.assertRaises(ValueError):
                from_json(str(path), detect_symmetry=False)

    def test_from_abstract(self) -> None:
        """Convert an in-memory abstract network to a Problem."""
        network = abstract_reactions(
            ["C>>C"],
            canonicalize=False,
            save_as=None,
        )
        problem, truth = from_abstract(network)
        self.assertEqual(problem.entities, ("A",))
        self.assertEqual(truth, {"A": "C"})


if __name__ == "__main__":
    unittest.main()
